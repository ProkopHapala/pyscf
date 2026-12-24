#!/usr/bin/env python
# Copyright 2014-2019 The PySCF Developers. All Rights Reserved.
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

'''
Non-relativistic Unrestricted Kohn-Sham
'''


import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf, uhf
from pyscf.dft import rks

def get_veff(ks, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
    '''Coulomb + XC functional for UKS.  See pyscf/dft/rks.py
    :func:`get_veff` fore more details.
    '''
    if mol is None: mol = ks.mol
    if dm is None: dm = ks.make_rdm1()
    if not isinstance(dm, numpy.ndarray):
        dm = numpy.asarray(dm)
    if dm.ndim == 2:  # RHF DM
        logger.warn(ks, 'Incompatible dm dimension. Treat dm as RHF density matrix.')
        dm = numpy.repeat(dm[None]*.5, 2, axis=0)
    backend = getattr(ks, 'backend', 1)  # 1=CPU, 2=GPU, 3=both, as in rks.get_veff
    if backend & 2 and ks.__dict__.get('_xc_gpu_plan') is None and '_gpu_profile_args' in ks.__dict__:
        from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
        apply_gpu_profile(ks, **ks._gpu_profile_args, keep_scf_kw=True)  # new geometry after reset(), e.g. scanners
    if ks.grids.coords is None:
        ks.initialize_grids(mol, dm)

    t0 = (logger.process_clock(), logger.perf_counter())

    ground_state = (dm.ndim == 3 and dm.shape[0] == 2)

    ni = ks._numint
    incremental_jk = (ks._eri is None and ks.direct_scf and
                      getattr(vhf_last, 'vj', None) is not None)
    j_future = None
    gpu_nlc = rks._gpu_nlc(ks)
    if (backend == 2 and hermi != 2 and (not ni.libxc.is_hybrid_xc(ks.xc) or rks._hybrid_overlaps_j(ks)) and (not ks.do_nlc() or gpu_nlc)
        and getattr(getattr(ks, 'with_df', None), 'backend', 1) == 1 and getattr(ks, 'overlap_j_xc', True)):
        # CPU DF-J of the total density on the worker thread while the GPU does XC, as in rks.get_veff
        ddm = dm - numpy.asarray(dm_last) if incremental_jk else dm
        j_future = rks._get_j_overlap_pool().submit(ks.get_j, mol, ddm[0]+ddm[1], hermi)
    if hermi == 2:  # because rho = 0
        n, exc, vxc = (0,0), 0, 0
    else:
        max_memory = ks.max_memory - lib.current_memory()[0]
        if backend & 2:
            plan = getattr(ks, '_xc_gpu_plan', None)
            if plan is None or getattr(ks, '_gpu_xc_path', None) != 'onthefly':
                raise RuntimeError('GPU UKS needs an on-the-fly profile, e.g. apply_gpu_profile(mf, "production_box_gemm_gto"), before kernel()')
            n, exc, vxc = plan.nr_uks_hermite_onthefly(dm, profile=ks.__dict__.get('_gpu_profile', False))
        if backend & 1:
            n_gpu, exc_gpu, vxc_gpu = (n, exc, vxc) if backend & 2 else (0, 0, 0)
            n, exc, vxc = ni.nr_uks(mol, ks.grids, ks.xc, dm, max_memory=max_memory)
            if backend & 2:
                logger.info(ks, 'GPU/CPU comparison: nelec_err=%.2e exc_err=%.2e vxc_max_err=%.2e', abs(sum(n) - n_gpu), abs(exc - exc_gpu), abs(vxc - vxc_gpu).max())
        logger.debug(ks, 'nelec by numeric integration = %s', n)
        if ks.do_nlc() and not gpu_nlc:
            if ni.libxc.is_nlc(ks.xc):
                xc = ks.xc
            else:
                assert ni.libxc.is_nlc(ks.nlc)
                xc = ks.nlc
            n, enlc, vnlc = ni.nr_nlc_vxc(mol, ks.nlcgrids, xc, dm[0]+dm[1],
                                          max_memory=max_memory)
            exc += enlc
            vxc += vnlc
            logger.debug(ks, 'nelec with nlc grids = %s', n)
        t0 = logger.timer(ks, 'vxc', *t0)

    if incremental_jk:
        dm_last = numpy.asarray(dm_last)
        dm = numpy.asarray(dm)
        assert dm_last.ndim == 0 or dm_last.ndim == dm.ndim
        _dm = dm - dm_last
    else:
        _dm = dm
    if not ni.libxc.is_hybrid_xc(ks.xc):
        vk = None
        vj = ks.get_j(mol, _dm[0]+_dm[1], hermi) if j_future is None else j_future.result()
        if incremental_jk:
            vj += vhf_last.vj
        vxc += vj
    else:
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(ks.xc, spin=mol.spin)
        if rks._gpu_rsh_k(ks):  # all prefactors included
            from pyscf.OpenCL.df_k import get_k_rsh
            vk = get_k_rsh(ks, _dm)
            if j_future is None:
                vj = ks.get_j(mol, _dm, hermi)
        elif j_future is not None:  # omega == 0, K on the GPU after XC
            vk = ks.get_k(mol, _dm, hermi)
            vk *= hyb
        elif omega == 0:
            vj, vk = ks.get_jk(mol, _dm, hermi)
            vk *= hyb
        elif alpha == 0: # LR=0, only SR exchange
            vj = ks.get_j(mol, _dm, hermi)
            vk = ks.get_k(mol, _dm, hermi, omega=-omega)
            vk *= hyb
        elif hyb == 0: # SR=0, only LR exchange
            vj = ks.get_j(mol, _dm, hermi)
            vk = ks.get_k(mol, _dm, hermi, omega=omega)
            vk *= alpha
        else: # SR and LR exchange with different ratios
            vj, vk = ks.get_jk(mol, _dm, hermi)
            vk *= hyb
            vklr = ks.get_k(mol, _dm, hermi, omega=omega)
            vklr *= (alpha - hyb)
            vk += vklr
        vj = vj[0] + vj[1] if j_future is None else j_future.result()
        if incremental_jk:
            vj += vhf_last.vj
            vk += vhf_last.vk
        vxc += vj - vk

        if ground_state:
            exc -=(numpy.einsum('ij,ji', dm[0], vk[0]).real +
                   numpy.einsum('ij,ji', dm[1], vk[1]).real) * .5
    if ground_state:
        ecoul = numpy.einsum('ij,ji', dm[0]+dm[1], vj).real * .5
    else:
        ecoul = None

    vxc = lib.tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=vk)
    return vxc

def get_vsap(ks, mol=None):
    '''Superposition of atomic potentials

    S. Lehtola, Assessment of initial guesses for self-consistent
    field calculations. Superposition of Atomic Potentials: simple yet
    efficient, J. Chem. Theory Comput. 15, 1593 (2019). DOI:
    10.1021/acs.jctc.8b01089. arXiv:1810.11659.

    This function evaluates the effective charge of a neutral atom,
    given by exchange-only LDA on top of spherically symmetric
    unrestricted Hartree-Fock calculations as described in

    S. Lehtola, L. Visscher, E. Engel, Efficient implementation of the
    superposition of atomic potentials initial guess for electronic
    structure calculations in Gaussian basis sets, J. Chem. Phys., in
    press (2020).

    The potentials have been calculated for the ground-states of
    spherically symmetric atoms at the non-relativistic level of theory
    as described in

    S. Lehtola, "Fully numerical calculations on atoms with fractional
    occupations and range-separated exchange functionals", Phys. Rev. A
    101, 012516 (2020). DOI: 10.1103/PhysRevA.101.012516

    using accurate finite-element calculations as described in

    S. Lehtola, "Fully numerical Hartree-Fock and density functional
    calculations. I. Atoms", Int. J. Quantum Chem. e25945 (2019).
    DOI: 10.1002/qua.25945

    .. note::
        This function will modify the input ks object.

    Args:
        ks : an instance of :class:`RKS`
            XC functional are controlled by ks.xc attribute.  Attribute
            ks.grids might be initialized.

    Returns:
        matrix Vsap = Vnuc + J + Vxc.
    '''
    Vsap = rks.get_vsap(ks, mol)
    return numpy.asarray([Vsap, Vsap])

def energy_elec(ks, dm=None, h1e=None, vhf=None):
    if dm is None: dm = ks.make_rdm1()
    if h1e is None: h1e = ks.get_hcore()
    if vhf is None or getattr(vhf, 'ecoul', None) is None:
        vhf = ks.get_veff(ks.mol, dm)
    if not (isinstance(dm, numpy.ndarray) and dm.ndim == 2):
        dm = dm[0] + dm[1]
    return rks.energy_elec(ks, dm, h1e, vhf)


class UKS(rks.KohnShamDFT, uhf.UHF):
    '''Unrestricted Kohn-Sham
    See pyscf/dft/rks.py RKS class for document of the attributes'''
    def __init__(self, mol, xc='LDA,VWN'):
        uhf.UHF.__init__(self, mol)
        rks.KohnShamDFT.__init__(self, xc)

    def dump_flags(self, verbose=None):
        uhf.UHF.dump_flags(self, verbose)
        rks.KohnShamDFT.dump_flags(self, verbose)
        return self

    def initialize_grids(self, mol=None, dm=None):
        ground_state = (isinstance(dm, numpy.ndarray)
                        and dm.ndim == 3 and dm.shape[0] == 2)
        if ground_state:
            dm = numpy.asarray(dm[0] + dm[1])
            super().initialize_grids(mol, dm)
        else:
            super().initialize_grids(mol)
        return self

    get_veff = get_veff
    get_vsap = get_vsap
    energy_elec = energy_elec

    init_guess_by_vsap = rks.init_guess_by_vsap

    def nuc_grad_method(self):
        from pyscf.grad import uks
        return uks.Gradients(self)

    def to_hf(self):
        '''Convert to UHF object.'''
        return self._transfer_attrs_(self.mol.UHF())

    to_gpu = lib.to_gpu
