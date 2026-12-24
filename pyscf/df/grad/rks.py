#!/usr/bin/env python
#
# This code was copied from the data generation program of Tencent Alchemy
# project (https://github.com/tencent-alchemy).
#

#
# Copyright 2019 Tencent America LLC. All Rights Reserved.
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


import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.grad import rhf as rhf_grad
from pyscf.grad import rks as rks_grad
from pyscf.df.grad import rhf as df_rhf_grad


def j_force_async(ks_grad, *args, **kwargs):
    '''Start get_j_force() on the worker thread of the SCF (its preparation on the CPU overlaps with XC and K on the GPU); returns a function that waits for it. Serial if ``mf.overlap_j_xc`` is False.'''
    if not getattr(ks_grad.base, 'overlap_j_xc', True):
        return lambda: df_rhf_grad.get_j_force(ks_grad, *args, **kwargs)
    from pyscf.dft.rks import _get_j_overlap_pool
    return _get_j_overlap_pool().submit(df_rhf_grad.get_j_force, ks_grad, *args, **kwargs).result


def get_veff(ks_grad, mol=None, dm=None):
    '''Coulomb + XC functional
    '''
    if mol is None: mol = ks_grad.mol
    if dm is None: dm = ks_grad.base.make_rdm1()
    t0 = (logger.process_clock(), logger.perf_counter())

    mf = ks_grad.base
    ni = mf._numint
    grids, nlcgrids = rks_grad._initialize_grids(ks_grad)

    plan = rks_grad._gpu_xc_plan(ks_grad, grids)
    if plan is not None and numpy.ndim(dm) == 2:
        # Per-atom forces are formed directly; the returned matrix holds only what is left for the CPU (hybrid J/K).
        aux = numpy.zeros((mol.natm, 3))
        hybrid = ni.libxc.is_hybrid_xc(mf.xc)
        k_force = hybrid and df_rhf_grad.can_k_force(mf)
        if k_force or not hybrid:
            j_force = j_force_async(ks_grad, mol, dm, engine='gpu' if ks_grad._nuc_in_veff else 'auto', nuc=ks_grad._nuc_in_veff)
        de = plan.nr_rks_xc_force(dm)
        t0 = logger.timer(ks_grad, 'vxc (GPU)', *t0)
        if hybrid and not k_force:
            veff, aux_jk = _get_jk_veff(ks_grad, mol, dm)
            if ks_grad.auxbasis_response:
                aux = aux_jk
        else:
            if k_force:
                from pyscf.OpenCL.df_k import k_operators
                de += df_rhf_grad.get_k_force(ks_grad, mol, dm, ops=k_operators(mf), engine='auto')
            de += j_force()
            veff = numpy.zeros((3,) + numpy.shape(dm))
        return lib.tag_array(veff, exc1_grid=None, exc1_atom=de, aux=aux)

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, ks_grad.max_memory*.9-mem_now)
    if ks_grad.grid_response:
        exc, vxc = rks_grad.get_vxc_full_response(
            ni, mol, grids, mf.xc, dm,
            max_memory=max_memory, verbose=ks_grad.verbose)
        if mf.do_nlc():
            if ni.libxc.is_nlc(mf.xc):
                xc = mf.xc
            else:
                xc = mf.nlc
            enlc, vnlc = rks_grad.get_nlc_vxc_full_response(
                ni, mol, nlcgrids, xc, dm,
                max_memory=max_memory, verbose=ks_grad.verbose)
            exc += enlc
            vxc += vnlc
        logger.debug1(ks_grad, 'sum(grids response) %s', exc.sum(axis=0))
    else:
        exc, vxc = rks_grad.get_vxc(
            ni, mol, grids, mf.xc, dm,
            max_memory=max_memory, verbose=ks_grad.verbose)
        if mf.do_nlc():
            if ni.libxc.is_nlc(mf.xc):
                xc = mf.xc
            else:
                xc = mf.nlc
            enlc, vnlc = rks_grad.get_nlc_vxc(
                ni, mol, nlcgrids, xc, dm,
                max_memory=max_memory, verbose=ks_grad.verbose)
            vxc += vnlc
    t0 = logger.timer(ks_grad, 'vxc', *t0)

    if not ni.libxc.is_hybrid_xc(mf.xc):
        vj = ks_grad.get_j(mol, dm)
        vxc += vj
        if ks_grad.auxbasis_response:
            e1_aux = vj.aux.sum ((0,1))
    else:
        vjk, e1_aux = _get_jk_veff(ks_grad, mol, dm)
        vxc += vjk

    if ks_grad.auxbasis_response:
        logger.debug1(ks_grad, 'sum(auxbasis response) %s', e1_aux.sum(axis=0))
        vxc = lib.tag_array(vxc, exc1_grid=exc, aux=e1_aux)
    else:
        vxc = lib.tag_array(vxc, exc1_grid=exc)
    return vxc


def _get_jk_veff(ks_grad, mol, dm):
    '''vj - vk/2 of a (range-separated) hybrid and its auxiliary-basis response'''
    mf = ks_grad.base
    ni = mf._numint
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    if omega == 0: # Don't erase the .aux tags!
        vj, vk = ks_grad.get_jk(mol, dm)
        vk[:] *= hyb
        if ks_grad.auxbasis_response:
            vk.aux *= hyb
    elif alpha == 0: # LR=0, only SR exchange
        vj = ks_grad.get_j(mol, dm)
        vk = ks_grad.get_k(mol, dm, omega=-omega)
        vk[:] *= hyb
        if ks_grad.auxbasis_response:
            vk.aux *= hyb
    elif hyb == 0: # SR=0, only LR exchange
        vj = ks_grad.get_j(mol, dm)
        vk = ks_grad.get_k(mol, dm, omega=omega)
        vk[:] *= alpha
        if ks_grad.auxbasis_response:
            vk.aux *= alpha
    else: # SR and LR exchange with different ratios
        vj, vk = ks_grad.get_jk(mol, dm)
        vk[:] *= hyb
        if ks_grad.auxbasis_response:
            vk.aux *= hyb
        vklr = ks_grad.get_k(mol, dm, omega=omega)
        vklr[:] *= (alpha - hyb)
        if ks_grad.auxbasis_response:
            vklr.aux *= (alpha - hyb)
        vk[:] += vklr
        vk.aux[:] += vklr.aux[:]
    e1_aux = (vj.aux - vk.aux * .5).sum((0,1)) if ks_grad.auxbasis_response else None
    return vj - vk * .5, e1_aux


class Gradients(rks_grad.Gradients):

    _keys = {'with_df', 'auxbasis_response'}

    def __init__(self, mf):
        rks_grad.Gradients.__init__(self, mf)

    # Whether to include the response of DF auxiliary basis when computing
    # nuclear gradients of J/K matrices
    auxbasis_response = True

    get_jk = df_rhf_grad.Gradients.get_jk
    get_j = df_rhf_grad.Gradients.get_j
    get_k = df_rhf_grad.Gradients.get_k
    get_veff = get_veff

    _nuc_in_veff = False  # True only inside grad_elec, when get_veff forms the nuclear attraction force together with J on the GPU

    def _gpu_nuc(self):
        mf, mol = self.base, self.mol
        auxmol = getattr(mf.with_df, 'auxmol', None)
        if (auxmol is None or rks_grad._gpu_xc_plan(self, rks_grad._initialize_grids(self)[0]) is None or (mf._numint.libxc.is_hybrid_xc(mf.xc) and not df_rhf_grad.can_k_force(mf))
            or getattr(mf, 'with_x2c', None) or mol.has_ecp() or mol._pseudo or mol.nucmod
            or getattr(self.get_hcore, '__func__', None) is not rhf_grad.GradientsBase.get_hcore):  # e.g. QM/MM adds its own terms
            return False
        from pyscf.OpenCL.j_engine import use_gpu
        return use_gpu(mol, auxmol)

    def grad_elec(self, *args, **kwargs):
        self._nuc_in_veff = self._gpu_nuc()
        try:
            return rks_grad.Gradients.grad_elec(self, *args, **kwargs)
        finally:
            self._nuc_in_veff = False

    def hcore_generator(self, mol=None):
        if not self._nuc_in_veff:
            return rks_grad.Gradients.hcore_generator(self, mol)
        mol = self.mol if mol is None else mol
        h1 = -mol.intor('int1e_ipkin', comp=3)
        aoslices = mol.aoslice_by_atom()
        def hcore_deriv(atm_id):
            p0, p1 = aoslices[atm_id,2:]
            v = numpy.zeros_like(h1)
            v[:,p0:p1] = h1[:,p0:p1]
            return v + v.transpose(0,2,1)
        return hcore_deriv

    def extra_force(self, atom_id, envs):
        e1 = rks_grad.Gradients.extra_force(self, atom_id, envs)
        if self.auxbasis_response:
            e1 += envs['vhf'].aux[atom_id]
        return e1

Grad = Gradients
