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
from pyscf.grad import rks as rks_grad
from pyscf.grad import uks as uks_grad
from pyscf.df.grad import rhf as df_rhf_grad
from pyscf.df.grad import rks as df_rks_grad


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
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    if plan is not None and (not hybrid or df_rhf_grad.can_k_force(mf)):
        # Per-atom forces are formed directly, as in df/grad/rks.py; J depends on the total density only
        j_force = df_rks_grad.j_force_async(ks_grad, mol, dm[0]+dm[1], engine='gpu' if ks_grad._nuc_in_veff else 'auto', nuc=ks_grad._nuc_in_veff)
        de = plan.nr_uks_xc_force(dm)
        if hybrid:
            from pyscf.OpenCL.df_k import k_operators
            de += df_rhf_grad.get_k_force(ks_grad, mol, dm, ops=k_operators(mf), engine='auto')
        de += j_force()
        logger.timer(ks_grad, 'vxc + vj + vk forces', *t0)
        return lib.tag_array(numpy.zeros((2,3) + numpy.shape(dm)[1:]), exc1_grid=None, exc1_atom=de, aux=numpy.zeros((mol.natm, 3)))

    mem_now = lib.current_memory()[0]
    max_memory = max(2000, ks_grad.max_memory*.9-mem_now)
    if ks_grad.grid_response:
        exc, vxc = uks_grad.get_vxc_full_response(
                ni, mol, grids, mf.xc, dm,
                max_memory=max_memory, verbose=ks_grad.verbose)
        if mf.do_nlc():
            if ni.libxc.is_nlc(mf.xc):
                xc = mf.xc
            else:
                xc = mf.nlc
            enlc, vnlc = rks_grad.get_nlc_vxc_full_response(
                ni, mol, nlcgrids, xc, dm[0]+dm[1],
                max_memory=max_memory, verbose=ks_grad.verbose)
            exc += enlc
            vxc += vnlc
        logger.debug1(ks_grad, 'sum(grids response) %s', exc.sum(axis=0))
    else:
        exc, vxc = uks_grad.get_vxc(
                ni, mol, grids, mf.xc, dm,
                max_memory=max_memory, verbose=ks_grad.verbose)
        if mf.do_nlc():
            if ni.libxc.is_nlc(mf.xc):
                xc = mf.xc
            else:
                xc = mf.nlc
            enlc, vnlc = rks_grad.get_nlc_vxc(
                ni, mol, nlcgrids, xc, dm[0]+dm[1],
                max_memory=max_memory, verbose=ks_grad.verbose)
            vxc += vnlc
    t0 = logger.timer(ks_grad, 'vxc', *t0)

    if not ni.libxc.is_hybrid_xc(mf.xc):
        vj = ks_grad.get_j(mol, dm)
        vxc += vj[0] + vj[1]
        if ks_grad.auxbasis_response:
            e1_aux = vj.aux.sum ((0,1))
    else:
        """
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        vj, vk = ks_grad.get_jk(mol, dm)
        if ks_grad.auxbasis_response:
            vk.aux = vk.aux * hyb
        vk[:] *= hyb # inplace * for vk[:] to keep the .aux tag
        if omega != 0:  # For range separated Coulomb operator
            vk_lr = ks_grad.get_k(mol, dm, omega=omega)
            vk[:] += vk_lr * (alpha - hyb)
            if ks_grad.auxbasis_response:
                vk.aux[:] += vk_lr.aux * (alpha - hyb)
        vxc += vj[0] + vj[1] - vk
        if ks_grad.auxbasis_response:
            e1_aux = vj.aux.sum ((0,1))
            e1_aux -= numpy.trace (vk.aux, axis1=0, axis2=1)
        """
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
        vxc += vj[0] + vj[1] - vk
        if ks_grad.auxbasis_response:
            e1_aux = vj.aux.sum((0,1))
            e1_aux -= numpy.trace(vk.aux, axis1=0, axis2=1)

    if ks_grad.auxbasis_response:
        logger.debug1(ks_grad, 'sum(auxbasis response) %s', e1_aux.sum(axis=0))
        vxc = lib.tag_array(vxc, exc1_grid=exc, aux=e1_aux)
    else:
        vxc = lib.tag_array(vxc, exc1_grid=exc)
    return vxc


class Gradients(uks_grad.Gradients):

    _keys = {'with_df', 'auxbasis_response'}

    def __init__(self, mf):
        uks_grad.Gradients.__init__(self, mf)

    # Whether to include the response of DF auxiliary basis when computing
    # nuclear gradients of J/K matrices
    auxbasis_response = True
    get_jk = df_rhf_grad.Gradients.get_jk
    get_j = df_rhf_grad.Gradients.get_j
    get_k = df_rhf_grad.Gradients.get_k
    get_veff = get_veff

    _nuc_in_veff = False  # as in df/grad/rks.py
    _gpu_nuc = df_rks_grad.Gradients._gpu_nuc

    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        self._nuc_in_veff = self._gpu_nuc()
        try:
            return (df_rks_grad.grad_elec_nuc_in_veff if self._nuc_in_veff else uks_grad.Gradients.grad_elec)(self, mo_energy, mo_coeff, mo_occ, atmlst)
        finally:
            self._nuc_in_veff = False

    def extra_force(self, atom_id, envs):
        e1 = uks_grad.Gradients.extra_force(self, atom_id, envs)
        if self.auxbasis_response:
            e1 += envs['vhf'].aux[atom_id]
        return e1

Grad = Gradients
