#!/usr/bin/env python
# Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

'''Analytic GTH-PP integrals for open boundary conditions.

See also pyscf/pbc/gto/pseudo/pp_int.py
'''

import numpy as np
from pyscf import gto, lib
from pyscf.gto.mole import ATOM_OF, intor_cross

def get_gth_pp(mol):
    from pyscf.pbc.gto.pseudo import pp_int
    from pyscf.df import incore

    # Analytical integration for get_pp_loc_part1(cell).
    fakemol = pp_int.fake_cell_vloc(mol, 0)
    vpploc = 0
    if fakemol.nbas > 0:
        charges = fakemol.atom_charges()
        atmlst = fakemol._bas[:,ATOM_OF]
        v = incore.aux_e2(mol, fakemol, 'int3c2e', aosym='s2', comp=1)
        vpploc = np.einsum('...i,i->...', v, -charges[atmlst])

    intors = ('int3c2e', 'int3c1e', 'int3c1e_r2_origk',
              'int3c1e_r4_origk', 'int3c1e_r6_origk')
    for cn in range(1, 5):
        fakemol = pp_int.fake_cell_vloc(mol, cn)
        if fakemol.nbas > 0:
            v = incore.aux_e2(mol, fakemol, intors[cn], aosym='s2', comp=1)
            vpploc += np.einsum('...i->...', v)

    if isinstance(vpploc, np.ndarray):
        vpploc = lib.unpack_tril(vpploc)

    fakemol, hl_blocks = pp_int.fake_cell_vnl(mol)
    hl_dims = np.array([len(hl) for hl in hl_blocks])
    _bas = fakemol._bas
    ppnl_half = []
    intors = ('int1e_ovlp', 'int1e_r2_origi', 'int1e_r4_origi')
    for i, intor in enumerate(intors):
        fakemol._bas = _bas[hl_dims>i]
        if fakemol.nbas > 0:
            ppnl_half.append(intor_cross(intor, fakemol, mol))
        else:
            ppnl_half.append(None)
    fakemol._bas = _bas

    nao = mol.nao
    offset = [0] * 3
    for ib, hl in enumerate(hl_blocks):
        l = fakemol.bas_angular(ib)
        nd = 2 * l + 1
        hl_dim = hl.shape[0]
        ilp = np.empty((hl_dim, nd, nao))
        for i in range(hl_dim):
            p0 = offset[i]
            if ppnl_half[i] is None:
                ilp[i] = 0.
            else:
                ilp[i] = ppnl_half[i][p0:p0+nd]
            offset[i] = p0 + nd
        vpploc += np.einsum('ilp,ij,jlq->pq', ilp.conj(), hl, ilp)
    return vpploc


def fake_mol_ion(mol, r_ion=0.7):
    '''Fake mol with one normalized s-Gaussian per charged atom of width r_ion (alpha = 0.5 / r_ion^2).'''
    natm = mol.natm
    fake_env = [mol.atom_coords().ravel()]
    fake_atm = mol._atm.copy()
    fake_atm[:, gto.PTR_COORD] = np.arange(0, natm * 3, 3)
    ptr = natm * 3
    fake_bas = []
    half_sph_norm = 0.5 / np.pi**0.5
    r_arr = np.broadcast_to(np.asarray(r_ion, dtype=np.float64), (natm,))
    for ia in range(natm):
        if mol.atom_charge(ia) == 0:
            continue
        alpha = 0.5 / r_arr[ia]**2
        norm = half_sph_norm / gto.gaussian_int(2, alpha)
        fake_env.append([alpha, norm])
        fake_bas.append([ia, 0, 1, 1, 0, ptr, ptr + 1, 0])
        ptr += 2
    fm = mol.copy(deep=False)
    fm._atm = np.asarray(fake_atm, dtype=np.int32)
    fm._bas = np.asarray(fake_bas, dtype=np.int32).reshape(-1, gto.BAS_SLOTS)
    fm._env = np.asarray(np.hstack(fake_env), dtype=np.double)
    return fm


def get_v_ion(mol, r_ion=0.7):
    '''Analytic <mu | -sum_a Z_a erf(|r - R_a| / (sqrt(2) r_ion)) / |r - R_a| | nu>.'''
    from pyscf.df import incore
    fm = fake_mol_ion(mol, r_ion=r_ion)
    if fm.nbas == 0:
        return np.zeros((mol.nao, mol.nao))
    charges = fm.atom_charges()
    atmlst = fm._bas[:, ATOM_OF]
    v = incore.aux_e2(mol, fm, 'int3c2e', aosym='s2', comp=1)
    return lib.unpack_tril(np.einsum('...i,i->...', v, -charges[atmlst]))


def get_hcore_short(mol, r_ion=0.7):
    '''T + V_PP^GTH - V_ion(r_ion): exact analytic short-range core Hamiltonian for GPW.'''
    return mol.intor_symmetric('int1e_kin') + get_gth_pp(mol) - get_v_ion(mol, r_ion=r_ion)


def e_self_ion(mol, r_ion=0.7):
    '''Self-interaction energy of smooth Gaussian ionic charges of width r_ion.'''
    z = mol.atom_charges()
    r_arr = np.broadcast_to(np.asarray(r_ion, dtype=np.float64), (mol.natm,))
    return float(np.sum(z * z / (2.0 * np.sqrt(np.pi) * r_arr)))


def e_ovlp_and_grad(mol, r_ion=0.7):
    '''Short-range overlap energy E_nn - E_gauss_ion_ion and its nuclear gradient (natm, 3).'''
    from scipy.special import erfc
    z = mol.atom_charges()
    r = mol.atom_coords()
    r_arr = np.broadcast_to(np.asarray(r_ion, dtype=np.float64), (mol.natm,))
    dr = r[:, None, :] - r[None, :, :]
    dist = np.linalg.norm(dr, axis=2)
    s = np.sqrt(2.0 * (r_arr[:, None]**2 + r_arr[None, :]**2))
    mask = ~np.eye(mol.natm, dtype=bool)
    d_safe = np.where(mask, dist, 1.0)
    u = d_safe / s
    zz = z[:, None] * z[None, :]
    e_pair = np.where(mask, zz * erfc(u) / d_safe, 0.0)
    e_ovlp = 0.5 * float(e_pair.sum())
    # d/dR [erfc(R/s) / R] = -(erfc(u)/R^2 + 2/(sqrt(pi)*s*R) * exp(-u^2)) * (dr / R)
    dfac = np.where(mask, -zz * (erfc(u) / d_safe**3 + (2.0 / (np.sqrt(np.pi) * s * d_safe**2)) * np.exp(-u * u)), 0.0)
    grad = np.einsum('ij,ijx->ix', dfac, dr)
    return e_ovlp, grad


def _add_3c_grad(mol, fakemol, intor, dm, grad, weights=None, scale=1.0):
    '''Contract exact analytic nuclear gradient of sum_k w_k (ij|k) with symmetric dm into grad.'''
    if fakemol.nbas == 0:
        return
    aoslices = mol.aoslice_by_atom()
    shls_slice = (0, mol.nbas, 0, mol.nbas, mol.nbas, mol.nbas + fakemol.nbas)
    v = (mol + fakemol).intor(intor, comp=3, shls_slice=shls_slice)
    if weights is not None:
        v = v * (scale * weights)[None, None, None, :]
    elif scale != 1.0:
        v = v * scale
    v_sum = v.sum(axis=3)
    for ia in range(mol.natm):
        p0, p1 = aoslices[ia][2:]
        grad[ia] += -2.0 * np.einsum('xij,ij->x', v_sum[:, p0:p1, :], dm[p0:p1, :])
    g_k = 2.0 * np.einsum('xijk,ij->kx', v, dm)
    for k, ia in enumerate(fakemol._bas[:, ATOM_OF]):
        grad[ia] += g_k[k]


def gth_pp_grad(mol, dm):
    '''Exact analytic nuclear gradient of GTH PP (local + nonlocal) contracted with symmetric dm.'''
    from pyscf.pbc.gto.pseudo import pp_int as pbc_pp
    dm = np.asarray(dm)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    nao = mol.nao
    aoslices = mol.aoslice_by_atom()
    grad = np.zeros((mol.natm, 3))

    fm0 = pbc_pp.fake_cell_vloc(mol, 0)
    if fm0.nbas > 0:
        w0 = -fm0.atom_charges()[fm0._bas[:, ATOM_OF]]
        _add_3c_grad(mol, fm0, 'int3c2e_ip1', dm, grad, weights=w0)
    for cn, intor in enumerate(('int3c1e_ip1', 'int3c1e_ip1_r2_origk', 'int3c1e_ip1_r4_origk', 'int3c1e_ip1_r6_origk'), 1):
        _add_3c_grad(mol, pbc_pp.fake_cell_vloc(mol, cn), intor, dm, grad)

    fm, hl_blocks = pbc_pp.fake_cell_vnl(mol)
    if fm.nbas == 0:
        return grad
    hl_dims = np.array([len(hl) for hl in hl_blocks])
    _bas = fm._bas
    p_half, dp_half = [], []
    for i, (it, it2, sgn) in enumerate((('int1e_ovlp', 'int1e_ipovlp', -1.0), ('int1e_r2_origi', 'int1e_r2_origi_ip2', 1.0), ('int1e_r4_origi', 'int1e_r4_origi_ip2', 1.0))):
        fm._bas = _bas[hl_dims > i]
        if fm.nbas > 0:
            p_half.append(intor_cross(it, fm, mol))
            dp_half.append(sgn * intor_cross(it2, fm, mol, comp=3))
        else:
            p_half.append(None)
            dp_half.append(None)
    fm._bas = _bas
    offset = [0, 0, 0]
    dppnl_ao = np.zeros((3, nao, nao))
    for ib, hl in enumerate(hl_blocks):
        l = fm.bas_angular(ib)
        nd = 2 * l + 1
        d = hl.shape[0]
        ilp = np.zeros((d, nd, nao))
        dilp = np.zeros((d, 3, nd, nao))
        for i in range(d):
            p0 = offset[i]
            ilp[i] = p_half[i][p0:p0 + nd]
            dilp[i] = dp_half[i][:, p0:p0 + nd]
            offset[i] = p0 + nd
        dmat = np.einsum('ixlp,ij,jlq->xpq', dilp, hl, ilp)
        dppnl_ao += dmat
        grad[fm._bas[ib, ATOM_OF]] += 2.0 * np.einsum('xpq,pq->x', dmat, dm)
    for ia in range(mol.natm):
        p0, p1 = aoslices[ia][2:]
        grad[ia] += -2.0 * np.einsum('xpq,pq->x', dppnl_ao[:, p0:p1, :], dm[p0:p1, :])
    return grad


def v_ion_grad(mol, dm, r_ion=0.7):
    '''Exact analytic nuclear gradient of V_ion(r_ion) contracted with symmetric dm.'''
    dm = np.asarray(dm)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    grad = np.zeros((mol.natm, 3))
    fm = fake_mol_ion(mol, r_ion=r_ion)
    if fm.nbas > 0:
        w = -fm.atom_charges()[fm._bas[:, ATOM_OF]]
        _add_3c_grad(mol, fm, 'int3c2e_ip1', dm, grad, weights=w)
    return grad


def hcore_short_grad(mol, dm, r_ion=0.7):
    '''Exact analytic nuclear gradient of H_core_short = T + V_PP^GTH - V_ion(r_ion) contracted with dm.'''
    dm = np.asarray(dm)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    grad = gth_pp_grad(mol, dm) - v_ion_grad(mol, dm, r_ion=r_ion)
    h1_kin = -mol.intor('int1e_ipkin', comp=3)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        grad[ia] += 2.0 * np.einsum('xij,ij->x', h1_kin[:, p0:p1, :], dm[p0:p1, :])
    return grad


def get_gth_vnl(mol):
    '''Analytic nonlocal GTH PP matrix V_nl (nao, nao) without local V_loc (fast 2c integrals).'''
    from pyscf.pbc.gto.pseudo import pp_int as pbc_pp
    nao = mol.nao
    vnl = np.zeros((nao, nao))
    fm, hl_blocks = pbc_pp.fake_cell_vnl(mol)
    if fm.nbas == 0:
        return vnl
    hl_dims = np.array([len(hl) for hl in hl_blocks])
    _bas = fm._bas
    ppnl_half = []
    for i, intor in enumerate(('int1e_ovlp', 'int1e_r2_origi', 'int1e_r4_origi')):
        fm._bas = _bas[hl_dims > i]
        ppnl_half.append(intor_cross(intor, fm, mol) if fm.nbas > 0 else None)
    fm._bas = _bas
    offset = [0, 0, 0]
    for ib, hl in enumerate(hl_blocks):
        l = fm.bas_angular(ib)
        nd = 2 * l + 1
        d = hl.shape[0]
        ilp = np.empty((d, nd, nao))
        for i in range(d):
            p0 = offset[i]
            ilp[i] = ppnl_half[i][p0:p0 + nd]
            offset[i] = p0 + nd
        vnl += np.einsum('ilp,ij,jlq->pq', ilp, hl, ilp)
    return vnl


def get_hcore_vnl(mol):
    '''T + V_nl^GTH: 2-center core Hamiltonian when local V_loc - V_ion (vbar) is on the GPW fine grid.'''
    return mol.intor_symmetric('int1e_kin') + get_gth_vnl(mol)


def hcore_vnl_grad(mol, dm):
    '''Exact analytic nuclear gradient of T + V_nl^GTH contracted with symmetric dm (fast 2c integrals).'''
    from pyscf.pbc.gto.pseudo import pp_int as pbc_pp
    dm = np.asarray(dm)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    nao = mol.nao
    aoslices = mol.aoslice_by_atom()
    grad = np.zeros((mol.natm, 3))
    h1_kin = -mol.intor('int1e_ipkin', comp=3)
    for ia in range(mol.natm):
        p0, p1 = aoslices[ia][2:]
        grad[ia] += 2.0 * np.einsum('xij,ij->x', h1_kin[:, p0:p1, :], dm[p0:p1, :])

    fm, hl_blocks = pbc_pp.fake_cell_vnl(mol)
    if fm.nbas == 0:
        return grad
    hl_dims = np.array([len(hl) for hl in hl_blocks])
    _bas = fm._bas
    p_half, dp_half = [], []
    for i, (it, it2, sgn) in enumerate((('int1e_ovlp', 'int1e_ipovlp', -1.0), ('int1e_r2_origi', 'int1e_r2_origi_ip2', 1.0), ('int1e_r4_origi', 'int1e_r4_origi_ip2', 1.0))):
        fm._bas = _bas[hl_dims > i]
        if fm.nbas > 0:
            p_half.append(intor_cross(it, fm, mol))
            dp_half.append(sgn * intor_cross(it2, fm, mol, comp=3))
        else:
            p_half.append(None)
            dp_half.append(None)
    fm._bas = _bas
    offset = [0, 0, 0]
    dppnl_ao = np.zeros((3, nao, nao))
    for ib, hl in enumerate(hl_blocks):
        l = fm.bas_angular(ib)
        nd = 2 * l + 1
        d = hl.shape[0]
        ilp = np.zeros((d, nd, nao))
        dilp = np.zeros((d, 3, nd, nao))
        for i in range(d):
            p0 = offset[i]
            ilp[i] = p_half[i][p0:p0 + nd]
            dilp[i] = dp_half[i][:, p0:p0 + nd]
            offset[i] = p0 + nd
        # Fast contraction: tmp = (hl @ ilp) @ dm  (no full nao x nao per block!)
        w_ilp = np.einsum('ij,jlq->ilq', hl, ilp)              # (d, nd, nao)
        dm_w = np.einsum('ilq,pq->ilp', w_ilp, dm)             # (d, nd, nao)
        grad[fm._bas[ib, ATOM_OF]] += 2.0 * np.einsum('ixlp,ilp->x', dilp, dm_w)
        # AO center contribution: sum_{i,l} dilp[i,x,l,p] * dm_w[i,l,p] summed per atom!
        f_ao = -2.0 * np.einsum('ixlp,ilp->px', dilp, dm_w)    # (nao, 3)
        for ia in range(mol.natm):
            p0, p1 = aoslices[ia][2:]
            grad[ia] += f_ao[p0:p1].sum(axis=0)
    return grad


def gth_pp_hcore_deriv(mol):
    '''Return hcore_deriv(atm_id) -> (3, nao, nao) for T + V_PP^GTH (used by grad.rhf.hcore_generator).'''
    from pyscf.pbc.gto.pseudo import pp_int as pbc_pp
    nao = mol.nao
    aoslices = mol.aoslice_by_atom()
    # Accumulate AO-center derivatives h1_ao (3, nao, nao) and per-atom PP-center derivatives pp_ctr[ia] (3, nao, nao)
    h1_ao = -mol.intor('int1e_ipkin', comp=3)
    pp_ctr = np.zeros((mol.natm, 3, nao, nao))

    def _acc_3c(fakemol, intor, weights=None):
        if fakemol.nbas == 0:
            return
        shls_slice = (0, mol.nbas, 0, mol.nbas, mol.nbas, mol.nbas + fakemol.nbas)
        v = (mol + fakemol).intor(intor, comp=3, shls_slice=shls_slice)
        if weights is not None:
            v = v * weights[None, None, None, :]
        h1_ao[:] -= v.sum(axis=3)
        for k, ia in enumerate(fakemol._bas[:, ATOM_OF]):
            pp_ctr[ia] += v[:, :, :, k]

    fm0 = pbc_pp.fake_cell_vloc(mol, 0)
    if fm0.nbas > 0:
        _acc_3c(fm0, 'int3c2e_ip1', -fm0.atom_charges()[fm0._bas[:, ATOM_OF]])
    for cn, intor in enumerate(('int3c1e_ip1', 'int3c1e_ip1_r2_origk', 'int3c1e_ip1_r4_origk', 'int3c1e_ip1_r6_origk'), 1):
        _acc_3c(pbc_pp.fake_cell_vloc(mol, cn), intor)

    fm, hl_blocks = pbc_pp.fake_cell_vnl(mol)
    if fm.nbas > 0:
        hl_dims = np.array([len(hl) for hl in hl_blocks])
        _bas = fm._bas
        p_half, dp_half = [], []
        for i, (it, it2, sgn) in enumerate((('int1e_ovlp', 'int1e_ipovlp', -1.0), ('int1e_r2_origi', 'int1e_r2_origi_ip2', 1.0), ('int1e_r4_origi', 'int1e_r4_origi_ip2', 1.0))):
            fm._bas = _bas[hl_dims > i]
            if fm.nbas > 0:
                p_half.append(intor_cross(it, fm, mol))
                dp_half.append(sgn * intor_cross(it2, fm, mol, comp=3))
            else:
                p_half.append(None)
                dp_half.append(None)
        fm._bas = _bas
        offset = [0, 0, 0]
        for ib, hl in enumerate(hl_blocks):
            l = fm.bas_angular(ib)
            nd = 2 * l + 1
            d = hl.shape[0]
            ilp = np.zeros((d, nd, nao))
            dilp = np.zeros((d, 3, nd, nao))
            for i in range(d):
                p0 = offset[i]
                ilp[i] = p_half[i][p0:p0 + nd]
                dilp[i] = dp_half[i][:, p0:p0 + nd]
                offset[i] = p0 + nd
            dmat = np.einsum('ixlp,ij,jlq->xpq', dilp, hl, ilp)
            h1_ao[:] -= dmat
            pp_ctr[fm._bas[ib, ATOM_OF]] += dmat

    def hcore_deriv(atm_id):
        p0, p1 = aoslices[atm_id][2:]
        out = pp_ctr[atm_id].copy()
        out[:, p0:p1, :] += h1_ao[:, p0:p1, :]
        return out + out.transpose(0, 2, 1)

    return hcore_deriv
