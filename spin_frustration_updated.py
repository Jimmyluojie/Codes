
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod
from operator import index as integer_index
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


ArrayLike = np.ndarray


def _validate_spin(j: float) -> float:
    j = float(j)
    if not np.isfinite(j) or j < 0 or not np.isclose(2 * j, round(2 * j), atol=1e-10, rtol=0.0):
        raise ValueError(
            f"Invalid spin {j!r}. Spins must be non-negative integers or half-integers."
        )
    return round(2 * j) / 2.0


def _validate_tolerance(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def _validate_site_index(site: int, n_sites: Optional[int] = None) -> int:
    try:
        site = integer_index(site)
    except TypeError as exc:
        raise TypeError("Site indices must be integers.") from exc
    if site < 0 or (n_sites is not None and site >= n_sites):
        raise IndexError("Site index out of range.")
    return site


@lru_cache(maxsize=None)
def spin_matrices(j: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return the SU(2) spin-j matrices (I, Sx, Sy, Sz) in the basis
    |j,m> with m = j, j-1, ..., -j.
    """
    j = _validate_spin(j)

    d = int(round(2 * j + 1))
    m = j - np.arange(d, dtype=float)

    Jz = np.diag(m).astype(complex)

    # coefficients for J_+
    coeff = np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1))
    Jp = np.diag(coeff, k=1).astype(complex)
    Jm = Jp.conj().T

    Jx = 0.5 * (Jp + Jm)
    Jy = (Jp - Jm) / (2.0j)
    I = np.eye(d, dtype=complex)

    return I, Jx, Jy, Jz


ZERO_TENSOR = ((0., 0., 0.),) * 3


@lru_cache(maxsize=64)
def _hilbert_space(spins: Tuple[float, ...]) -> "SpinHilbertSpace":
    """Reuse operator caches for every system built on the same spin tuple."""
    return SpinHilbertSpace(spins)


@dataclass(frozen=True)
class Bond:
    """
    Ordered bond. The DMI vector is interpreted for the ordered pair (i, j)
    through D · (S_i x S_j). Reversing the bond order changes the sign of the
    DMI contribution unless D is also negated. gamma multiplies S_i^T gamma S_j
    and may have nonzero trace; J is the separate dot-product coefficient.
    """
    i: int
    j: int
    J: float
    D: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gamma: Tuple[Tuple[float, float, float], ...] = ZERO_TENSOR

    def __post_init__(self) -> None:
        gamma = np.asarray(self.gamma, dtype=float)
        if gamma.shape != (3, 3) or not np.isfinite(gamma).all() or not np.array_equal(gamma, gamma.T):
            raise ValueError("gamma must be a finite symmetric 3x3 matrix.")
        object.__setattr__(self, "gamma", tuple(tuple(map(float, row)) for row in gamma))

        object.__setattr__(self, "i", _validate_site_index(self.i))
        object.__setattr__(self, "j", _validate_site_index(self.j))
        if self.i == self.j:
            raise ValueError("A bond must connect two different sites.")
        coupling = float(self.J)
        dvec = np.asarray(self.D, dtype=float)
        if dvec.shape != (3,) or not np.all(np.isfinite(dvec)):
            raise ValueError("D must be a finite 3-component vector.")
        if not np.isfinite(coupling):
            raise ValueError("J must be finite.")
        object.__setattr__(self, "J", coupling)
        object.__setattr__(self, "D", tuple(float(x) for x in dvec))


@dataclass
class GroundStateManifold:
    energy: float
    vectors: np.ndarray  # shape (degeneracy, dim)
    degeneracy: int


@dataclass
class FrustrationResult:
    ground_energy: float
    degeneracy: int
    per_bond: Dict[Tuple[int, int], float]
    average: float
    total: float
    global_metric: float
    definition: str
    energy_penalty: Optional[float] = None  # unnormalized, in spin energy units


@dataclass
class CouplingScanResult:
    scanned_bond: Tuple[int, int]
    bond_index: int
    scan_param: str
    j_values: np.ndarray
    ground_energies: np.ndarray
    degeneracies: np.ndarray
    global_average: np.ndarray
    global_total: np.ndarray
    global_metric: np.ndarray
    per_bond: Dict[Tuple[int, int], np.ndarray]
    definition: str

    @property
    def scan_values(self) -> np.ndarray:
        """Values of the scanned parameter, including DMI components."""
        return self.j_values


class SpinHilbertSpace:
    """
    Hilbert-space utilities for arbitrary local spins.
    """

    def __init__(self, spins: Sequence[float]) -> None:
        if len(spins) == 0:
            raise ValueError("At least one spin is required.")
        self.spins = tuple(_validate_spin(s) for s in spins)
        self.n_sites = len(self.spins)
        self.dims = tuple(int(round(2 * s + 1)) for s in self.spins)
        self.total_dim = prod(self.dims)
        self._identities = tuple(np.eye(d, dtype=complex) for d in self.dims)
        self._site_ops_cache: Dict[Tuple[int, str], np.ndarray] = {}         #cache for site operators S_axis(site)
        self._pair_permutation_cache: Dict[Tuple[int, int], Tuple[Tuple[int, ...], Tuple[int, ...], int]] = {}
        self._scatter_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._pair_gen_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._exchange_tensor_cache: Dict[Tuple[int, int], Tuple[Tuple[np.ndarray, ...], ...]] = {}
        self._sz_groups_cache: Optional[Tuple[Tuple[float, np.ndarray], ...]] = None
        self._total_sz_diag: Optional[np.ndarray] = None
        self._site_sz_diag: Optional[Tuple[np.ndarray, ...]] = None

    def pair_generators(self, i: int, j: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Local operators (S_i·S_j, D_x, D_y, D_z) on H_i ⊗ H_j.

        The three Dzyaloshinskii–Moriya generators are the Cartesian pieces of
        S_i × S_j, so a bond Hamiltonian is the linear combination
        J * dot + Dx * gx + Dy * gy + Dz * gz.
        """
        i = _validate_site_index(i, self.n_sites)
        j = _validate_site_index(j, self.n_sites)
        key = (i, j)
        cached = self._pair_gen_cache.get(key)
        if cached is not None:
            return cached

        _, sxi, syi, szi = self.local_spin_matrices(i)
        _, sxj, syj, szj = self.local_spin_matrices(j)
        dot = np.kron(sxi, sxj) + np.kron(syi, syj) + np.kron(szi, szj)
        gx = np.kron(syi, szj) - np.kron(szi, syj)
        gy = np.kron(szi, sxj) - np.kron(sxi, szj)
        gz = np.kron(sxi, syj) - np.kron(syi, sxj)
        cached = (dot, gx, gy, gz)
        self._pair_gen_cache[key] = cached
        return cached

    def exchange_tensor_products(self, i: int, j: int) -> Tuple[Tuple[np.ndarray, ...], ...]:
        """Local matrices S_i^a ⊗ S_j^b for the symmetric exchange tensor."""
        i = _validate_site_index(i, self.n_sites)
        j = _validate_site_index(j, self.n_sites)
        key = (i, j)
        cached = self._exchange_tensor_cache.get(key)
        if cached is not None:
            return cached
        left = self.local_spin_matrices(i)[1:]
        right = self.local_spin_matrices(j)[1:]
        cached = tuple(tuple(np.kron(left[a], right[b]) for b in range(3)) for a in range(3))
        self._exchange_tensor_cache[key] = cached
        return cached

    def sz_groups(self) -> Tuple[Tuple[float, np.ndarray], ...]:
        """Product-basis indices of each exact total-Sz sector."""
        if self._sz_groups_cache is None:
            ms_diag = self.total_sz_diagonal()
            unique_ms = np.unique(np.rint(2.0 * ms_diag).astype(int)) / 2.0
            self._sz_groups_cache = tuple(
                (float(ms), np.flatnonzero(ms_diag == ms)) for ms in unique_ms
            )
        return self._sz_groups_cache

    def local_spin_matrices(self, site: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        site = _validate_site_index(site, self.n_sites)
        return spin_matrices(self.spins[site])

    def site_operator(self, site: int, axis: str) -> np.ndarray:
        """
        Return the full-space operator S_axis(site).
        """
        site = _validate_site_index(site, self.n_sites)
        if not isinstance(axis, str) or axis.lower() not in {"x", "y", "z"}:
            raise ValueError("axis must be 'x', 'y', or 'z'.")
        key = (site, axis.lower())
        if key in self._site_ops_cache:
            return self._site_ops_cache[key]

        _, sx, sy, sz = self.local_spin_matrices(site)
        op_local = {"x": sx, "y": sy, "z": sz}[axis.lower()]

        mats = list(self._identities)
        mats[site] = op_local
        op = mats[0]
        for M in mats[1:]:
            op = np.kron(op, M)

        self._site_ops_cache[key] = op
        return op

    def total_sz_operator(self) -> np.ndarray:
        out = np.zeros((self.total_dim, self.total_dim), dtype=complex)
        for site in range(self.n_sites):
            out += self.site_operator(site, "z")
        return out

    def total_sz_diagonal(self) -> np.ndarray:
        """
        Diagonal of S^z_tot in the natural product basis, built without forming the
        full operator.
        """
        if self._total_sz_diag is not None:
            return self._total_sz_diag

        site_ms = []
        for s in self.spins:
            d = int(round(2 * s + 1))
            site_ms.append(np.array([s - k for k in range(d)], dtype=float))

        out = site_ms[0]
        for arr in site_ms[1:]:
            out = (out[:, None] + arr[None, :]).reshape(-1)

        self._total_sz_diag = out
        return out

    def site_sz_diagonals(self) -> Tuple[np.ndarray, ...]:
        """
        Diagonal of each local S^z in the product basis, without building the operator.
        """
        if self._site_sz_diag is not None:
            return self._site_sz_diag

        diags = []
        for site, spin in enumerate(self.spins):
            projection = spin - np.arange(self.dims[site], dtype=float)
            shape = [1] * self.n_sites
            shape[site] = self.dims[site]
            diags.append(np.broadcast_to(projection.reshape(shape), self.dims).reshape(-1).copy())
        self._site_sz_diag = tuple(diags)
        return self._site_sz_diag

    def _scatter_plan(self, i: int, j: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Row and column indices that place a two-site matrix into the product basis.

        ``columns`` has shape (spectator_count, local_dim). Row ``a`` of the local
        matrix is written at ``base + local_offsets[a]``.
        """
        i = _validate_site_index(i, self.n_sites)
        j = _validate_site_index(j, self.n_sites)
        key = (i, j)
        cached = self._scatter_cache.get(key)
        if cached is not None:
            return cached
        if i == j:
            raise ValueError("Two-site operator requires i != j.")

        dims = self.dims
        stride = [1] * self.n_sites
        for site in range(self.n_sites - 2, -1, -1):
            stride[site] = stride[site + 1] * dims[site + 1]

        others = [site for site in range(self.n_sites) if site != i and site != j]
        if others:
            grids = np.meshgrid(*[np.arange(dims[site]) for site in others], indexing="ij")
            base = np.zeros(grids[0].size, dtype=np.int64)
            for grid, site in zip(grids, others):
                base += grid.reshape(-1).astype(np.int64) * np.int64(stride[site])
        else:
            base = np.zeros(1, dtype=np.int64)

        left, right = np.meshgrid(np.arange(dims[i]), np.arange(dims[j]), indexing="ij")
        local_offsets = (left * stride[i] + right * stride[j]).reshape(-1).astype(np.int64)
        columns = base[:, None] + local_offsets[None, :]
        rows = tuple(base + offset for offset in local_offsets)
        plan = (rows, columns)
        self._scatter_cache[key] = plan
        return plan

    def accumulate_two_site_operator(self, hamiltonian: np.ndarray, op_ij: np.ndarray, i: int, j: int) -> None:
        """Add a two-site operator into a dense Hamiltonian in the product basis."""
        rows, columns = self._scatter_plan(i, j)
        local_dim = self.dims[i] * self.dims[j]
        op = np.asarray(op_ij, dtype=hamiltonian.dtype).reshape(local_dim, local_dim)
        if op.shape != (local_dim, local_dim):
            raise ValueError(f"Two-site operator must have shape {(local_dim, local_dim)}.")
        for row_index, row_targets in enumerate(rows):
            hamiltonian[row_targets[:, None], columns] += op[row_index]

    def _pair_layout(self, i: int, j: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], int]:
        i = _validate_site_index(i, self.n_sites)
        j = _validate_site_index(j, self.n_sites)
        key = (i, j)
        if key in self._pair_permutation_cache:
            return self._pair_permutation_cache[key]

        if not (0 <= i < self.n_sites and 0 <= j < self.n_sites):
            raise IndexError("Site index out of range.")
        if i == j:
            raise ValueError("Two-site operator requires i != j.")

        perm = (i, j) + tuple(k for k in range(self.n_sites) if k not in (i, j))
        inv = tuple(np.argsort(perm))
        local_dim = self.dims[i] * self.dims[j]
        self._pair_permutation_cache[key] = (perm, inv, local_dim)
        return perm, inv, local_dim

    def apply_two_site_operator(
        self,
        psi: np.ndarray,
        op_ij: np.ndarray,
        i: int,
        j: int,
    ) -> np.ndarray:
        """
        Apply a two-site operator op_ij defined on H_i ⊗ H_j directly to a full
        state vector without explicitly embedding a huge full-space matrix.
        """
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        if psi.size != self.total_dim:
            raise ValueError(
                f"State has size {psi.size}, expected {self.total_dim}."
            )

        perm, inv, local_dim = self._pair_layout(i, j)
        op_ij = np.asarray(op_ij, dtype=complex)
        if op_ij.shape != (local_dim, local_dim):
            raise ValueError(f"Two-site operator must have shape {(local_dim, local_dim)}.")
        psi_tensor = psi.reshape(self.dims)
        psi_perm = np.transpose(psi_tensor, perm).reshape(local_dim, -1)
        out_perm = op_ij @ psi_perm
        perm_dims = tuple(self.dims[k] for k in perm)
        out = np.transpose(out_perm.reshape(perm_dims), inv).reshape(-1)
        return out

    def embed_two_site_operator(
        self,
        op_ij: np.ndarray,
        i: int,
        j: int,
    ) -> np.ndarray:
        """
        Explicitly embed a two-site operator into the full Hilbert space.
        Index scatter writes only the product-basis entries the operator
        touches. Frustration overlaps use direct application instead.
        """
        _, _, local_dim = self._pair_layout(i, j)
        op_ij = np.asarray(op_ij)
        if op_ij.shape != (local_dim, local_dim):
            raise ValueError(f"Two-site operator must have shape {(local_dim, local_dim)}.")
        if not np.issubdtype(op_ij.dtype, np.number):
            raise ValueError("Two-site operator must be numeric.")
        matrix = np.zeros((self.total_dim, self.total_dim), dtype=np.complex128)
        self.accumulate_two_site_operator(matrix, op_ij, i, j)
        return matrix

    def basis_label(self, index: int) -> str:
        """
        Product-basis label |m1,m2,...>.
        """
        if not (0 <= index < self.total_dim):
            raise IndexError("Basis index out of range.")

        idx = index
        labels = []
        for dim, s in zip(reversed(self.dims), reversed(self.spins)):
            digit = idx % dim
            idx //= dim
            m = s - digit
            labels.append(f"{m:g}")
        return "|" + ",".join(reversed(labels)) + ">"


class SpinSystem:
    """
    - arbitrary graph through an explicit bond list
    - arbitrary local spins
    - no global-variable bugs
    - frustration computed without full-space bond projectors
    - cached single-site operators and tensor-permutation layouts
    """

    def __init__(
        self, spins: Sequence[float], bonds: Sequence[Bond], *,
        coordinates: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
    ) -> None:
        validated = tuple(_validate_spin(s) for s in spins)
        self.space = _hilbert_space(validated)
        self.bonds = tuple(bonds)
        self._validate_bonds()
        self.coordinates = None
        if coordinates is not None:
            xyz = np.asarray(coordinates, dtype=float)
            if xyz.shape != (self.n_sites, 3) or not np.isfinite(xyz).all():
                raise ValueError("coordinates must contain one finite Cartesian triple per site (angstrom).")
            self.coordinates = tuple(tuple(map(float, row)) for row in xyz)

        self._hamiltonian_cache: Optional[np.ndarray] = None
        self._gs_cache: Dict[Tuple[bool, float, float], GroundStateManifold] = {}
        self._local_projector_cache: Dict[Tuple[Bond, float], np.ndarray] = {}
        self._local_bond_h_cache: Dict[Bond, np.ndarray] = {}

    @property
    def n_sites(self) -> int:
        return self.space.n_sites

    @property
    def spins(self) -> Tuple[float, ...]:
        return self.space.spins

    @property
    def dims(self) -> Tuple[int, ...]:
        return self.space.dims

    @property
    def total_dim(self) -> int:
        return self.space.total_dim

    def bond_vector(self, bond: Bond) -> np.ndarray:
        """Oriented displacement r_j - r_i, in angstrom."""
        if self.coordinates is None:
            raise ValueError("Site coordinates are required for bond geometry.")
        return np.subtract(self.coordinates[bond.j], self.coordinates[bond.i])

    def bond_length(self, bond: Bond) -> float:
        return float(np.linalg.norm(self.bond_vector(bond)))

    def _validate_bonds(self) -> None:
        seen = set()
        for b in self.bonds:
            if not (0 <= b.i < self.n_sites and 0 <= b.j < self.n_sites):
                raise IndexError(f"Bond {(b.i, b.j)} uses an invalid site index.")
            if (b.i, b.j) in seen:
                raise ValueError(f"Duplicate ordered bond {(b.i, b.j)}.")
            seen.add((b.i, b.j))

    def _bonds_conserve_sz(self, bonds: Sequence[Bond], tol: float = 0.0) -> bool:
        # Oppositely ordered entries contribute opposite cross products.
        transverse = {
            (b.i, b.j): b.D[:2] for b in bonds
            if (b.D[0] or b.D[1]) and self.spins[b.i] and self.spins[b.j]
        }
        # A symmetric exchange tensor is axial iff xx=yy and xy=xz=yz=0.
        tensors = {}
        for b in bonds:
            if b.gamma != ZERO_TENSOR and self.spins[b.i] and self.spins[b.j]:
                pair = tuple(sorted((b.i, b.j)))
                tensors[pair] = tensors.get(pair, 0.) + np.asarray(b.gamma)
        for tensor in tensors.values():
            if max(abs(tensor[0, 0] - tensor[1, 1]), abs(tensor[0, 1]),
                   abs(tensor[0, 2]), abs(tensor[1, 2])) > tol:
                return False
        for (i, j), (dx, dy) in transverse.items():
            reverse_x, reverse_y = transverse.get((j, i), (0.0, 0.0))
            if abs(dx - reverse_x) > tol or abs(dy - reverse_y) > tol:
                return False
        return True

    def commutes_with_total_sz(self, tol: float = 0.0) -> bool:
        """Check axial symmetry of the net exchange on each pair. Solvers use the exact default."""
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and non-negative.")
        return self._bonds_conserve_sz(self.bonds, tol)

    def _use_ms_blocks(self, requested: Optional[bool], bonds: Sequence[Bond]) -> bool:
        if requested is not None and not requested:
            return False
        conserved = self._bonds_conserve_sz(bonds)
        if requested and not conserved:
            raise ValueError("H does not commute with total Sz. Use full-space diagonalization.")
        return conserved

    def _pair_generators(self, i: int, j: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Local operators (S_i·S_j, D_x, D_y, D_z) on H_i ⊗ H_j."""
        return self.space.pair_generators(i, j)

    def local_bond_hamiltonian(self, bond: Bond) -> np.ndarray:
        """
        Two-site Hamiltonian h_ij acting only on H_i ⊗ H_j:
            J S_i·S_j + D·(S_i × S_j) + S_i^T gamma S_j
        """
        key = bond
        if key in self._local_bond_h_cache:
            return self._local_bond_h_cache[key]

        dot, gx, gy, gz = self._pair_generators(bond.i, bond.j)
        Hloc = bond.J * dot
        Dx, Dy, Dz = bond.D
        if Dx or Dy or Dz:
            Hloc += Dx * gx + Dy * gy + Dz * gz

        if bond.gamma != ZERO_TENSOR:
            tensors = self.space.exchange_tensor_products(bond.i, bond.j)
            for a, row in enumerate(bond.gamma):
                for b, coefficient in enumerate(row):
                    if coefficient:
                        Hloc += coefficient * tensors[a][b]
        self._local_bond_h_cache[key] = Hloc
        return Hloc

    def _hamiltonian_dtype(self, bonds: Optional[Sequence[Bond]] = None) -> np.dtype:
        """
        Real storage is valid for Heisenberg exchange and for gamma components
        that never multiply a single S^y. A DMI term, or a gamma entry with
        exactly one y index, makes the matrix complex.
        """
        bonds = self.bonds if bonds is None else bonds
        for bond in bonds:
            if any(bond.D):
                return np.dtype(np.complex128)
            gamma = bond.gamma
            if gamma[0][1] or gamma[1][0] or gamma[1][2] or gamma[2][1]:
                return np.dtype(np.complex128)
        return np.dtype(np.float64)

    def hamiltonian(self) -> np.ndarray:
        """
        Full Hamiltonian in the product basis.
        """
        if self._hamiltonian_cache is not None:
            return self._hamiltonian_cache

        dtype = self._hamiltonian_dtype()
        H = np.zeros((self.total_dim, self.total_dim), dtype=dtype)
        for bond in self.bonds:
            local = self.local_bond_hamiltonian(bond)
            if dtype == np.float64 and np.iscomplexobj(local):
                local = np.real(local)
            self.space.accumulate_two_site_operator(H, local, bond.i, bond.j)

        self._hamiltonian_cache = H
        return H

    def _validate_ms_conservation(self, H: np.ndarray, tol: float) -> None:
        """Check [H, Sz_tot] using its diagonal, in quadratic time."""
        if H.shape != (self.total_dim, self.total_dim):
            raise ValueError(f"H must have shape {(self.total_dim, self.total_dim)}.")
        if not np.all(np.isfinite(H)):
            raise ValueError("H must contain only finite values.")
        ms_diag = self.space.total_sz_diagonal()
        # Normalize before squaring so the test is independent of energy units,
        # including when the supplied matrix has extremely small entries.
        magnitude = max(H.real.max(), -H.real.min(), H.imag.max(), -H.imag.min())
        if magnitude == 0:
            return
        h_norm_sq = 0.0
        commutator_sq = 0.0
        for start in range(0, self.total_dim, 64):
            stop = min(start + 64, self.total_dim)
            block = H[start:stop]
            weights = (block.real / magnitude) ** 2 + (block.imag / magnitude) ** 2
            delta_ms = ms_diag[None, :] - ms_diag[start:stop, None]
            h_norm_sq += np.sum(weights)
            commutator_sq += np.sum(weights * delta_ms ** 2)
        commutator_norm = np.sqrt(commutator_sq)
        scale = np.sqrt(h_norm_sq) * np.linalg.norm(ms_diag)
        if commutator_norm > tol * scale:
            raise ValueError(
                "Cannot restrict to a fixed Ms sector because H does not commute "
                "with S^z_tot within tolerance. Use full-space diagonalization "
                "(use_ms_blocks=False) or remove non-conserving terms."
            )

    def _sz_groups(self) -> Tuple[Tuple[float, np.ndarray], ...]:
        """Product-basis indices of each exact total-Sz sector."""
        return self.space.sz_groups()

    def restrict_to_ms(self, H: np.ndarray, ms_target: float, tol: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
        """Return a conserved Ms block and its product-basis indices.

        For the supplied matrix, tol bounds the relative Frobenius norm
        of the commutator. An unavailable Ms returns an empty block.
        """
        tol = _validate_tolerance(tol, "tol")
        ms_target = float(ms_target)
        if not np.isfinite(ms_target):
            raise ValueError("ms_target must be finite.")
        H = np.asarray(H)
        self._validate_ms_conservation(H, tol)
        ms_diag = self.space.total_sz_diagonal()
        idx = np.where(np.abs(ms_diag - ms_target) < tol)[0]
        return H[np.ix_(idx, idx)], idx

    @staticmethod
    def _embed_sector_vector(v_sector: np.ndarray, idx: np.ndarray, full_dim: int) -> np.ndarray:
        """
        Creates a complex vector of length full_dim, embedding the values from
        v_sector at positions specified by idx, with zeros elsewhere.
        """
        v = np.zeros(full_dim, dtype=complex)
        v[idx] = np.asarray(v_sector).reshape(-1)
        return v

    def ground_state_manifold(
        self,
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
    ) -> GroundStateManifold:
        """
        Compute the exact ground-state manifold.

        If use_ms_blocks is None, the code automatically uses M_s blocks only when
        the Hamiltonian conserves S^z_tot.
        """
        eig_tol = _validate_tolerance(eig_tol, "eig_tol")
        ms_tol = _validate_tolerance(ms_tol, "ms_tol")
        use_ms_blocks = self._use_ms_blocks(use_ms_blocks, self.bonds)
        cache_key = (use_ms_blocks, float(eig_tol), float(ms_tol))
        cached = self._gs_cache.get(cache_key)
        if cached is None:
            cached = self._ground_state_from_hamiltonian(
                self.hamiltonian(),
                use_ms_blocks=use_ms_blocks,
                eig_tol=eig_tol,
            )
            self._gs_cache[cache_key] = cached
        # Return a copy so a caller can rescale or reorder the vectors without
        # changing the manifold reused by later observables.
        return GroundStateManifold(
            energy=cached.energy,
            vectors=cached.vectors.copy(),
            degeneracy=cached.degeneracy,
        )

    def _ground_state_from_hamiltonian(
        self,
        H: np.ndarray,
        *,
        use_ms_blocks: bool,
        eig_tol: float,
    ) -> GroundStateManifold:
        if use_ms_blocks:
            blocks = [
                (idx, H[np.ix_(idx, idx)])
                for _, idx in self._sz_groups()
            ]
            return self._ground_state_from_blocks(blocks, eig_tol)

        evals, evecs = np.linalg.eigh(H)
        evals = np.asarray(np.real_if_close(evals), dtype=float)
        E0 = float(evals[0])
        gs_idx = np.flatnonzero(np.abs(evals - E0) < eig_tol)
        vectors = np.asarray(evecs[:, gs_idx].T, dtype=complex)
        return GroundStateManifold(energy=E0, vectors=vectors, degeneracy=int(gs_idx.size))

    def _append_sector_ground_states(
        self,
        idx: np.ndarray,
        evals_blk: np.ndarray,
        evecs_blk: np.ndarray,
        eig_tol: float,
        energies: List[float],
        vectors: List[np.ndarray],
    ) -> None:
        # Only a sector's lowest manifold can contribute to the global ground
        # manifold; avoid embedding every excited eigenvector.
        local_gs = np.flatnonzero(evals_blk - evals_blk[0] < eig_tol)
        for k in local_gs:
            energies.append(float(np.real_if_close(evals_blk[k])))
            vectors.append(self._embed_sector_vector(evecs_blk[:, k], idx, self.total_dim))

    def _ground_state_from_blocks(
        self,
        blocks: Sequence[Tuple[np.ndarray, np.ndarray]],
        eig_tol: float,
    ) -> GroundStateManifold:
        energies: List[float] = []
        vectors: List[np.ndarray] = []
        deferred: List[Tuple[np.ndarray, np.ndarray, float]] = []
        # Eigenvectors of a large sector cost more than its eigenvalues. Sectors
        # above this size are screened with eigvalsh and fully diagonalized only
        # when they can contain the ground manifold.
        eigenvector_cutoff = 192
        for idx, block in blocks:
            if block.size == 0:
                continue
            if block.shape[0] <= eigenvector_cutoff:
                evals_blk, evecs_blk = np.linalg.eigh(block)
                self._append_sector_ground_states(idx, evals_blk, evecs_blk, eig_tol, energies, vectors)
            else:
                lowest = float(np.real_if_close(np.linalg.eigvalsh(block)[0]))
                deferred.append((idx, block, lowest))

        if deferred:
            floor_candidates = [item[2] for item in deferred]
            if energies:
                floor_candidates.append(min(energies))
            floor = min(floor_candidates)
            # eigvalsh and eigh can disagree by a few ulps. The extra window only
            # decides which sectors to diagonalize; the caller still filters with eig_tol.
            window = eig_tol + 1e-8 * (1.0 + abs(floor))
            for idx, block, lowest in deferred:
                if lowest > floor + window:
                    continue
                evals_blk, evecs_blk = np.linalg.eigh(block)
                self._append_sector_ground_states(idx, evals_blk, evecs_blk, eig_tol, energies, vectors)

        if not energies:
            raise RuntimeError("No eigenvalue was computed.")

        order = np.argsort(energies)
        ordered_energies = np.asarray([energies[k] for k in order], dtype=float)
        ordered_vectors = np.asarray([vectors[k] for k in order], dtype=complex)
        E0 = float(ordered_energies[0])
        gs_idx = np.flatnonzero(np.abs(ordered_energies - E0) < eig_tol)
        return GroundStateManifold(
            energy=E0,
            vectors=ordered_vectors[gs_idx],
            degeneracy=int(gs_idx.size),
        )

    @staticmethod
    def local_ground_projector(Hloc: np.ndarray, eig_tol: float = 1e-10) -> Tuple[float, np.ndarray, int]:
        """
        Returns the ground state energy, projector onto the ground state
        subspace, and its degeneracy for a local Hamiltonian Hloc by
        diagonalizing it and selecting eigenvectors within eig_tol of the lowest
        eigenvalue.
        """
        eig_tol = _validate_tolerance(eig_tol, "eig_tol")
        evals, evecs = np.linalg.eigh(Hloc)
        E0 = float(np.real_if_close(evals[0]))
        idx = np.where(np.abs(evals - E0) < eig_tol)[0]
        P = np.zeros_like(Hloc, dtype=complex)
        for k in idx:
            v = evecs[:, k]
            P += np.outer(v, v.conj())
        return E0, P, len(idx)

    def local_bond_projector(self, bond: Bond, eig_tol: float = 1e-10) -> np.ndarray:
        """
        Returns the local ground state projector for a given bond in the spin
        system, using a cached value if available. Computes the projector via
        the local bond Hamiltonian and stores it for future use. The eig_tol
        parameter sets the eigenvalue tolerance.
        """
        eig_tol = _validate_tolerance(eig_tol, "eig_tol")
        key = (bond, eig_tol)
        if key in self._local_projector_cache:
            return self._local_projector_cache[key]

        _, P, _ = self.local_ground_projector(self.local_bond_hamiltonian(bond), eig_tol=eig_tol)
        self._local_projector_cache[key] = P
        return P

    def bond_projector_overlap_in_state(
        self,
        psi: np.ndarray,
        bond: Bond,
        eig_tol: float = 1e-10,
    ) -> float:
        """
        Return <psi|P_ij|psi> using the local projector P_ij, applied directly in the
        full Hilbert space without explicitly building a full projector matrix.
        """
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        norm = np.vdot(psi, psi).real
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("State vector must have finite, non-zero norm.")

        Pij = self.local_bond_projector(bond, eig_tol=eig_tol)
        Ppsi = self.space.apply_two_site_operator(psi, Pij, bond.i, bond.j)
        return float((np.vdot(psi, Ppsi) / norm).real)

    def bond_energy_expectation_in_state(
        self,
        psi: np.ndarray,
        bond: Bond,
    ) -> float:
        """
        Return <psi|h_ij|psi> for one bond Hamiltonian h_ij.
        """
        psi = np.asarray(psi, dtype=complex).reshape(-1)
        norm = np.vdot(psi, psi).real
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("State vector must have finite, non-zero norm.")

        hij = self.local_bond_hamiltonian(bond)
        hpsi = self.space.apply_two_site_operator(psi, hij, bond.i, bond.j)
        return float((np.vdot(psi, hpsi) / norm).real)


    def energy_frustration(
        self,
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
        *,
        heisenberg_only: bool = False,
    ) -> FrustrationResult:
        """
        Energy-normalized frustration:
            F = (E_GS - E_min) / (E_max - E_min)

        Here E_min and E_max are obtained by summing the minimum and maximum
        eigenvalues of each local bond Hamiltonian h_ij. The per-bond values are
        defined analogously from the bond-resolved expectation values.
        heisenberg_only evaluates the isotropic J terms in the complete
        ground manifold, using their own spectral widths and local minima.
        """
        gs = self.ground_state_manifold(
            use_ms_blocks=use_ms_blocks,
            eig_tol=eig_tol,
            ms_tol=ms_tol,
        )
        return self._energy_frustration_from_ground_state(gs, eig_tol, heisenberg_only=heisenberg_only)

    def energy_lower_bound_gap(
        self,
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
    ) -> float:
        """
        Return the absolute frustration gap

            Delta = E0 - sum_{<ij>} e_ij^min

        where E0 is the exact ground-state energy of the full Hamiltonian and
        e_ij^min is the minimum eigenvalue of the local bond Hamiltonian h_ij.

        A strictly positive gap indicates frustration in the energetic lower-bound
        sense: no global state can minimize every bond simultaneously.
        """
        gs = self.ground_state_manifold(
            use_ms_blocks=use_ms_blocks,
            eig_tol=eig_tol,
            ms_tol=ms_tol,
        )

        emin_total = 0.0
        for bond in self.bonds:
            evals = np.linalg.eigvalsh(self.local_bond_hamiltonian(bond))
            emin_total += float(np.real_if_close(evals[0]))

        gap = float(gs.energy - emin_total)
        if abs(gap) < eig_tol:
            return 0.0
        return gap

    def is_frustrated_lower_bound(
        self,
        *,
        criterion_tol: float = 1e-10,
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
    ) -> bool:
        """
        Boolean form of the criterion E0 > sum e_ij^min.

        Returns True when the lower-bound gap is greater than criterion_tol.
        """
        criterion_tol = float(criterion_tol)
        if not np.isfinite(criterion_tol) or criterion_tol < 0:
            raise ValueError("criterion_tol must be finite and non-negative.")
        gap = self.energy_lower_bound_gap(
            use_ms_blocks=use_ms_blocks,
            eig_tol=eig_tol,
            ms_tol=ms_tol,
        )
        return bool(gap > criterion_tol)

    def frustration(
        self,
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
    ) -> FrustrationResult:
        """
        Compute the projector-based frustration
            f_ij = 1 - Tr(P_ij rho_GS),
        with rho_GS the equal-weight mixture over the exact ground-state manifold.
        """
        gs = self.ground_state_manifold(
            use_ms_blocks=use_ms_blocks,
            eig_tol=eig_tol,
            ms_tol=ms_tol,
        )
        return self._projector_frustration_from_ground_state(gs, eig_tol)

    def frustration_by_definition(
        self,
        definition: str = "projector",
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
    ) -> FrustrationResult:
        """
        Dispatch frustration calculation by definition name.

        Supported definitions:
        - "projector": local-projector incompatibility
        - "energy": energy-normalized frustration
        """
        definition = str(definition).strip().lower()
        if definition == "projector":
            return self.frustration(
                use_ms_blocks=use_ms_blocks,
                eig_tol=eig_tol,
                ms_tol=ms_tol,
            )
        if definition == "energy":
            return self.energy_frustration(
                use_ms_blocks=use_ms_blocks,
                eig_tol=eig_tol,
                ms_tol=ms_tol,
            )
        raise ValueError("definition must be 'projector' or 'energy'.")

    def _resolve_bond_reference(self, bond: Union[int, Tuple[int, int], Bond]) -> Tuple[int, Bond]:
        """
        Resolves a bond reference given as an index, ordered pair, or Bond
        object, returning a tuple of the bond index and the corresponding Bond
        instance. Raises an error if the reference is invalid or ambiguous.
        """
        if isinstance(bond, (int, np.integer)):
            if not (0 <= bond < len(self.bonds)):
                raise IndexError(f"Bond index {bond} out of range.")
            return bond, self.bonds[bond]

        if isinstance(bond, Bond):
            for idx, existing in enumerate(self.bonds):
                if existing == bond:
                    return idx, existing
            raise ValueError("The provided Bond object is not present in this SpinSystem.")

        if isinstance(bond, tuple) and len(bond) == 2:
            key = tuple(_validate_site_index(x, self.n_sites) for x in bond)
            matches = [idx for idx, existing in enumerate(self.bonds) if (existing.i, existing.j) == key]
            if not matches:
                raise ValueError(f"No bond with ordered pair {key} exists in this SpinSystem.")
            if len(matches) > 1:
                raise ValueError(
                    f"Multiple bonds match {key}; use an explicit bond index instead of the pair."
                )
            idx = matches[0]
            return idx, self.bonds[idx]

        raise TypeError("bond must be a bond index, an ordered pair (i, j), or a Bond object.")

    def with_bond_coupling(self, bond: Union[int, Tuple[int, int], Bond], J: float) -> "SpinSystem":
        """
        HELPER METHOD FOR SCANNING:
        Updates the coupling constant J 
        """
        bond_index, _ = self._resolve_bond_reference(bond)
        new_bonds = list(self.bonds)
        target = new_bonds[bond_index]
        new_bonds[bond_index] = replace(target, J=float(J))
        return SpinSystem(spins=self.spins, bonds=new_bonds, coordinates=self.coordinates)

    def scan_bond_coupling(
        self,
        bond: Union[int, Tuple[int, int], Bond],
        j_values: Optional[Sequence[float]] = None,
        *,
        scan_values: Optional[Sequence[float]] = None,
        scan_param: str = "J",
        frustration_definition: str = "projector",
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
    ) -> CouplingScanResult:
        """
        Vary the Heisenberg coupling J on one bond and track the global and partial
        frustration across the scan.

        Parameters
        ----------
        bond
            Bond to scan. Can be the bond index in ``self.bonds``, an ordered pair
            ``(i, j)``, or the exact ``Bond`` instance.
        j_values / scan_values
            Sequence of values to assign to the scanned bond parameter.
            ``j_values`` is kept for backward compatibility.
        scan_param
            One of {"J", "Dx", "Dy", "Dz"}.
        """
        bond_index, target_bond = self._resolve_bond_reference(bond)

        if j_values is not None and scan_values is not None:
            raise ValueError("Pass only one of j_values or scan_values, not both.")
        values_in = scan_values if scan_values is not None else j_values
        if values_in is None:
            raise ValueError("You must pass scan_values (or j_values for backward compatibility).")

        scan_param = str(scan_param).strip()
        if scan_param not in {"J", "Dx", "Dy", "Dz"}:
            raise ValueError("scan_param must be one of: 'J', 'Dx', 'Dy', 'Dz'.")

        j_values = np.array(values_in, dtype=float, copy=True)
        if j_values.ndim != 1 or j_values.size == 0:
            raise ValueError("scan values must be a non-empty 1D sequence.")
        if not np.all(np.isfinite(j_values)):
            raise ValueError("scan values must be finite.")

        return self._scan_varied_bonds(
            bond_indices=(bond_index,),
            anchor_index=bond_index,
            anchor_bond=target_bond,
            scan_values=j_values,
            scan_param=scan_param,
            frustration_definition=frustration_definition,
            use_ms_blocks=use_ms_blocks,
            eig_tol=eig_tol,
            ms_tol=ms_tol,
        )

    def _local_parameter_parts(self, bond: Bond, scan_param: str) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Split h_ij into a piece independent of ``scan_param`` and its generator."""
        dot, gx, gy, gz = self._pair_generators(bond.i, bond.j)
        if scan_param == "J":
            fixed_bond = replace(bond, J=0.)
            return self.local_bond_hamiltonian(fixed_bond), dot
        axis = {"Dx": 0, "Dy": 1, "Dz": 2}[scan_param]
        dmi = list(bond.D)
        dmi[axis] = 0.
        return self.local_bond_hamiltonian(replace(bond, D=dmi)), (gx, gy, gz)[axis]

    def _match_operator_dtype(self, operator: np.ndarray, dtype: np.dtype) -> np.ndarray:
        if dtype == np.float64 and np.iscomplexobj(operator):
            return np.real(operator)
        return np.asarray(operator, dtype=dtype)

    def _shifted_hamiltonians(
        self,
        bond_indices: Sequence[int],
        scan_param: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return ``(H_fixed, H_generator)`` for ``H(value) = H_fixed + value * H_generator``.

        Every listed bond receives the same replacement value of ``scan_param``.
        """
        varied = set(int(index) for index in bond_indices)
        dtype = np.dtype(np.complex128)
        if scan_param == "J" and self._hamiltonian_dtype() == np.float64:
            dtype = np.dtype(np.float64)
        fixed = np.zeros((self.total_dim, self.total_dim), dtype=dtype)
        generator = np.zeros((self.total_dim, self.total_dim), dtype=dtype)
        for index, bond in enumerate(self.bonds):
            if index not in varied:
                local = self._match_operator_dtype(self.local_bond_hamiltonian(bond), dtype)
                self.space.accumulate_two_site_operator(fixed, local, bond.i, bond.j)
                continue
            fixed_local, generator_local = self._local_parameter_parts(bond, scan_param)
            if fixed_local is not None:
                self.space.accumulate_two_site_operator(
                    fixed,
                    self._match_operator_dtype(fixed_local, dtype),
                    bond.i,
                    bond.j,
                )
            self.space.accumulate_two_site_operator(
                generator,
                self._match_operator_dtype(generator_local, dtype),
                bond.i,
                bond.j,
            )
        return fixed, generator

    def _bonds_at_parameter(
        self,
        bond_indices: Sequence[int],
        scan_param: str,
        value: float,
    ) -> Tuple[Bond, ...]:
        varied = set(int(index) for index in bond_indices)
        updated: List[Bond] = []
        component = {"Dx": 0, "Dy": 1, "Dz": 2}.get(scan_param)
        for index, bond in enumerate(self.bonds):
            if index not in varied:
                updated.append(bond)
                continue
            if scan_param == "J":
                updated.append(replace(bond, J=float(value)))
            else:
                dvec = list(bond.D)
                dvec[component] = float(value)
                updated.append(replace(bond, D=tuple(dvec)))
        return tuple(updated)

    def _frustration_for_bonds(
        self,
        bonds: Sequence[Bond],
        gs: GroundStateManifold,
        definition: str,
        eig_tol: float,
    ) -> FrustrationResult:
        if definition == "projector":
            return self._projector_frustration_from_ground_state(gs, eig_tol, bonds)
        return self._energy_frustration_from_ground_state(gs, eig_tol, bonds)

    def _projector_frustration_from_ground_state(
        self,
        gs: GroundStateManifold,
        eig_tol: float,
        bonds: Optional[Sequence[Bond]] = None,
    ) -> FrustrationResult:
        if bonds is None:
            bonds = self.bonds
        f_bonds: Dict[Tuple[int, int], float] = {}
        for bond in bonds:
            overlap_sum = 0.0
            for psi in gs.vectors:
                overlap_sum += self.bond_projector_overlap_in_state(psi, bond, eig_tol=eig_tol)
            overlap = overlap_sum / gs.degeneracy
            f_bonds[(bond.i, bond.j)] = 1.0 - overlap

        total = float(sum(f_bonds.values()))
        average = total / len(bonds) if bonds else 0.0
        return FrustrationResult(
            ground_energy=gs.energy,
            degeneracy=gs.degeneracy,
            per_bond=f_bonds,
            average=average,
            total=total,
            global_metric=average,
            definition="projector",
        )

    def _energy_frustration_from_ground_state(
        self,
        gs: GroundStateManifold,
        eig_tol: float,
        bonds: Optional[Sequence[Bond]] = None,
        *,
        heisenberg_only: bool = False,
    ) -> FrustrationResult:
        if bonds is None:
            bonds = self.bonds
        per_bond: Dict[Tuple[int, int], float] = {}
        emin_total = 0.0
        emax_total = 0.0

        component_energy = 0.0
        for bond in bonds:
            if heisenberg_only:
                bond = Bond(bond.i, bond.j, bond.J)
            hloc = self.local_bond_hamiltonian(bond)
            evals = np.linalg.eigvalsh(hloc)
            emin = float(np.real_if_close(evals[0]))
            emax = float(np.real_if_close(evals[-1]))
            emin_total += emin
            emax_total += emax

            e_avg = 0.0
            for psi in gs.vectors:
                e_avg += self.bond_energy_expectation_in_state(psi, bond)
            e_avg /= gs.degeneracy
            component_energy += e_avg

            denom = emax - emin
            if abs(denom) < eig_tol:
                per_bond[(bond.i, bond.j)] = 0.0
            else:
                per_bond[(bond.i, bond.j)] = (e_avg - emin) / denom

        total = float(sum(per_bond.values()))
        average = total / len(bonds) if bonds else 0.0

        energy_penalty = (component_energy if heisenberg_only else gs.energy) - emin_total
        denom_global = emax_total - emin_total
        if abs(denom_global) < eig_tol:
            global_metric = 0.0
        else:
            global_metric = energy_penalty / denom_global

        return FrustrationResult(
            ground_energy=gs.energy,
            degeneracy=gs.degeneracy,
            per_bond=per_bond,
            average=average,
            total=total,
            global_metric=float(global_metric),
            definition="energy",
            energy_penalty=float(energy_penalty),
        )

    def _scan_varied_bonds(
        self,
        *,
        bond_indices: Sequence[int],
        anchor_index: int,
        anchor_bond: Bond,
        scan_values: np.ndarray,
        scan_param: str,
        frustration_definition: str,
        use_ms_blocks: Optional[bool],
        eig_tol: float,
        ms_tol: float,
    ) -> CouplingScanResult:
        """
        Sweep one coupling component, shared by ``bond_indices``, without rebuilding
        the unchanged part of the Hamiltonian.
        """
        eig_tol = _validate_tolerance(eig_tol, "eig_tol")
        ms_tol = _validate_tolerance(ms_tol, "ms_tol")
        definition = str(frustration_definition).strip().lower()
        if definition not in {"projector", "energy"}:
            raise ValueError("definition must be 'projector' or 'energy'.")

        # Dx and Dy move amplitude between Sz sectors, so that family of
        # Hamiltonians is not block diagonal even when the starting point is.
        block_workspace = (
            scan_param in {"J", "Dz"} and self._use_ms_blocks(use_ms_blocks, self.bonds)
        )

        fixed, generator = self._shifted_hamiltonians(bond_indices, scan_param)
        dense_work = None
        block_fixed: List[Tuple[np.ndarray, np.ndarray]] = []
        block_gen: List[np.ndarray] = []
        block_work: List[np.ndarray] = []
        if block_workspace:
            for _, idx in self._sz_groups():
                block_fixed.append((idx, fixed[np.ix_(idx, idx)]))
                block_gen.append(generator[np.ix_(idx, idx)])
                block_work.append(np.empty_like(block_fixed[-1][1]))
            del fixed, generator
        else:
            dense_work = np.empty_like(fixed)

        point_count = scan_values.size
        energies = np.empty(point_count, dtype=float)
        degeneracies = np.empty(point_count, dtype=int)
        global_average = np.empty(point_count, dtype=float)
        global_total = np.empty(point_count, dtype=float)
        global_metric = np.empty(point_count, dtype=float)
        per_bond_series = {
            (bond.i, bond.j): np.empty(point_count, dtype=float)
            for bond in self.bonds
        }

        for k, value in enumerate(scan_values):
            point_bonds = self._bonds_at_parameter(bond_indices, scan_param, float(value))
            if block_workspace:
                blocks = []
                for (idx, fixed_block), gen_block, work in zip(block_fixed, block_gen, block_work):
                    np.multiply(gen_block, value, out=work)
                    np.add(fixed_block, work, out=work)
                    blocks.append((idx, work))
                gs = self._ground_state_from_blocks(blocks, eig_tol)
            else:
                np.multiply(generator, value, out=dense_work)
                np.add(fixed, dense_work, out=dense_work)
                gs = self._ground_state_from_hamiltonian(
                    dense_work,
                    use_ms_blocks=self._use_ms_blocks(use_ms_blocks, point_bonds),
                    eig_tol=eig_tol,
                )
            result = self._frustration_for_bonds(point_bonds, gs, definition, eig_tol)
            energies[k] = result.ground_energy
            degeneracies[k] = result.degeneracy
            global_average[k] = result.average
            global_total[k] = result.total
            global_metric[k] = result.global_metric
            for bond_key, frustration_value in result.per_bond.items():
                per_bond_series[bond_key][k] = frustration_value

        return CouplingScanResult(
            scanned_bond=(anchor_bond.i, anchor_bond.j),
            bond_index=anchor_index,
            scan_param=scan_param,
            j_values=scan_values,
            ground_energies=energies,
            degeneracies=degeneracies,
            global_average=global_average,
            global_total=global_total,
            global_metric=global_metric,
            per_bond=per_bond_series,
            definition=definition,
        )

    def plot_bond_coupling_scan(
        self,
        bond: Union[int, Tuple[int, int], Bond],
        j_values: Sequence[float],
        include_global_total: bool = False,
        include_per_bond: bool = True,
        show_scanned_bond_only: bool = False,
        frustration_definition: str = "projector",
        use_ms_blocks: Optional[bool] = None,
        eig_tol: float = 1e-10,
        ms_tol: float = 1e-12,
        ax: Optional[Axes] = None,
    ) -> Tuple[Figure, Axes, CouplingScanResult]:
        """
        Plot the frustration as a function of the coupling J on a selected bond.

        By default the plot contains:
        - the global average frustration
        - one curve for each bond's partial frustration

        Set ``include_global_total=True`` to also plot the summed frustration.
        Set ``show_scanned_bond_only=True`` to show only the varying bond among the
        partial-frustration curves.
        """
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator

        scan = self.scan_bond_coupling(
            bond=bond,
            j_values=j_values,
            frustration_definition=frustration_definition,
            use_ms_blocks=use_ms_blocks,
            eig_tol=eig_tol,
            ms_tol=ms_tol,
        )

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = ax.figure

        x = scan.j_values
        ax.plot(x, scan.global_metric, linewidth=2.5, label=f'{"energy-based frustration" if scan.definition == "energy" else scan.definition.capitalize() + " global metric"}')
        if include_global_total:
            ax.plot(x, scan.global_total, linewidth=2.0, linestyle='--', label='Global total frustration')

        if include_per_bond:
            for bond_key, y in scan.per_bond.items():
                if show_scanned_bond_only and bond_key != scan.scanned_bond:
                    continue
                label = f'Partial frustration {bond_key}'
                if bond_key == scan.scanned_bond:
                    label += ' [scanned bond]'
                ax.plot(x, y, linestyle=':', label=label)

        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        for spine in ax.spines.values():
            spine.set_color('black')
            spine.set_linewidth(1.2)
        ax.tick_params(
            axis='both',
            which='major',
            direction='in',
            top=True,
            right=True,
            length=6,
            width=1.2,
            colors='black',
            labelsize=10,
        )
        ax.tick_params(
            axis='both',
            which='minor',
            direction='in',
            top=True,
            right=True,
            length=3,
            width=1.0,
            colors='black',
        )
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())

        ax.set_xlabel(f'J on bond {scan.scanned_bond}')
        ax.set_ylabel('Frustration')
        ax.set_title(f'Frustration scan for bond {scan.scanned_bond}')
        ax.grid(False)
        ax.legend(frameon=True, framealpha=1.0, edgecolor='black', facecolor='white', fancybox=False)
        fig.tight_layout()
        return fig, ax, scan

    @classmethod
    def from_ring(
        cls,
        spins: Sequence[float],
        J: Sequence[float],
        D: Optional[Sequence[Sequence[float]]] = None,
        periodic: bool = True,
        *,
        coordinates: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
    ) -> "SpinSystem":
        """
        Convenience constructor matching the old notebook's nearest-neighbor ring
        convention. A periodic two-site ring includes both oriented links.
        Use periodic=False with one coupling for a molecular dimer.
        """
        n = len(spins)
        if n == 0:
            raise ValueError("At least one spin is required.")
        if periodic and n < 2:
            raise ValueError("A periodic ring requires at least two sites.")
        if len(J) != n and periodic:
            raise ValueError("For a periodic ring, J must have length N.")
        if not periodic and len(J) != n - 1:
            raise ValueError("For an open chain, J must have length N-1.")

        if D is None:
            if periodic:
                D = [(0.0, 0.0, 0.0)] * n
            else:
                D = [(0.0, 0.0, 0.0)] * (n - 1)
        if len(D) != (n if periodic else n - 1):
            raise ValueError("D must contain one 3-component vector per bond.")

        bonds = []
        last = n if periodic else n - 1
        for i in range(last):
            j = (i + 1) % n
            bonds.append(Bond(i=i, j=j, J=float(J[i]), D=tuple(float(x) for x in D[i])))
        return cls(spins=spins, bonds=bonds, coordinates=coordinates)
    
    


# def _demo() -> None:
#     # AFM triangle of three spin-1/2 sites
#     system = SpinSystem.from_ring(
#         spins=[0.5, 0.5, 0.5],
#         J=[10.0, 10.0, 10.0],
#         D=[(0.0, 0.0, 0.0)] * 3,
#         periodic=True,
#     )
#     result = system.frustration()
#     print("Ground-state energy:", result.ground_energy)
#     print("Ground-state degeneracy:", result.degeneracy)
#     print("Per-bond frustration:", result.per_bond)

#     scan_values = np.linspace(-2.0, 2.0, 21)
#     _, _, scan = system.plot_bond_coupling_scan((0, 1), scan_values, show_scanned_bond_only=True)
#     print("Scanned J values:", scan.j_values)
#     print("Global average frustration:", scan.global_average)
#     print("Average frustration:", result.average)
#     print("Total frustration:", result.total)


# if __name__ == "__main__":
#     _demo()
