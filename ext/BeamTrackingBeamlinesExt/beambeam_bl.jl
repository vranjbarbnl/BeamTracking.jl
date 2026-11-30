# Weak-strong beam-beam (BeamBeamParams): replaces the body of the element for any tracking
# method. The kernel and the map are documented in src/kernels/beambeam.jl.
@inline function beambeam(kc, bunch, ele)
  bb = ele.beambeamparams
  L = ele.universalparams.L
  iszero(L) || error("Elements with BeamBeamParams must have zero length, got L = $L")
  isnothing(ele.bmultipoleparams) && isnothing(ele.bendparams) && isnothing(ele.rfparams) &&
    isnothing(ele.patchparams) && isnothing(ele.mapparams) && isnothing(ele.emfieldparams) &&
    isnothing(ele.fourpotentialparams) && isnothing(ele.emultipoleparams) ||
    error("BeamBeamParams is not compatible with elements containing other field, patch or map parameter groups")
  # Radiation settings of the element are irrelevant: it has zero length
  return push(kc, make_kernel_call(BeamTracking.beambeam_kick!, beambeam_kernel_params(bunch.species, ele.ref.p_over_q_ref, bb)))
end

# The kernel arguments (boost, crab_weak, slices, hourglass, K), see beambeam_kick!
function beambeam_kernel_params(species, p_over_q_ref, bb)
  tilde_m, gamsqr_0, beta_0 = drift_params(species, p_over_q_ref)
  beta_gamma_0 = 1/tilde_m
  qw = chargeof(species)
  qs = bb.charge_strong
  # Classical radius of a unit charge with the mass of the weak particle: e^2/(4 pi eps0 m c^2)
  r0 = E_CHARGE*C_LIGHT^2*1e-7/massof(species)
  gs = bb.gamma_strong
  beta_s = iszero(gs) ? one(gs) : sqrt(1 - 1/gs^2)
  vfac = (1 + beta_0*beta_s)/(beta_0 + beta_s)
  n = bb.n_slice_strong
  K = 2*(bb.n_particle_strong/n)*qw*qs*r0/beta_gamma_0*vfac

  phi = bb.half_crossing_angle
  alpha = bb.crossing_plane
  sphi, cphi = sincos(phi)
  salpha, calpha = sincos(alpha)
  tphi = sphi/cphi
  boost = (sphi, cphi, tphi, salpha, calpha)

  crab_weak = iszero(bb.crab_ratio_weak) ? nothing :
              (bb.crab_ratio_weak*tphi, 2pi*bb.crab_freq_weak/C_LIGHT)

  # Strong slices in the head-on frame: z_k/cos(phi), transverse centroid from the residual crab
  ks = 2pi*bb.crab_freq_strong/C_LIGHT
  zc = BeamTracking.beambeam_slice_centroids(n, bb.sig_z_strong, bb.slice_method_strong)
  slices = ntuple(Val(n)) do k
    zk = zc[k]
    dk = tphi*(zk - bb.crab_ratio_strong*zk*BeamTracking.sincu(ks*zk))
    (zk/cphi, bb.x_offset_strong + dk*calpha, bb.y_offset_strong + dk*salpha)
  end

  # Slice variances along the collision point: sig^2(S) = sig*^2 (beta(S)/beta*),
  # beta(S) = beta* - 2 alpha* S + (1 + alpha*^2)/beta* S^2; beta* = 0: no hourglass
  sx2 = bb.sig_x_strong^2
  sy2 = bb.sig_y_strong^2
  bx, ax = bb.beta_x_strong, bb.alpha_x_strong
  by, ay = bb.beta_y_strong, bb.alpha_y_strong
  hx = iszero(bx) ? (sx2, zero(sx2), zero(sx2)) : (sx2, -2*ax*sx2/bx, (1 + ax^2)*sx2/bx^2)
  hy = iszero(by) ? (sy2, zero(sy2), zero(sy2)) : (sy2, -2*ay*sy2/by, (1 + ay^2)*sy2/by^2)
  hourglass = (hx..., hy...)
  return (boost, crab_weak, slices, hourglass, K)
end
