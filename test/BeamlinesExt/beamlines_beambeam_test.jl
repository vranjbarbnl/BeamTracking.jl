using Random

@testset "BeamBeam (weak-strong)" begin
  # Strong beam of the EIC design (275 GeV protons, PDR Table 4.20), weak beam 9 GeV electrons
  strong = (n_particle_strong=0.688e11, sig_x_strong=95e-6, sig_y_strong=8.5e-6, sig_z_strong=0.06,
            beta_x_strong=0.8, beta_y_strong=0.072)
  pc = 8.8965774239055e9
  function emap(; kw...)
    bl = Beamline([BeamBeam(; kw...)]; species_ref=Species("electron"), pc_ref=pc)
    return u -> (b = Bunch(v=reshape(collect(u), 1, 6), p_over_q_ref=bl.p_over_q_ref, species=Species("electron"));
                 track!(b, bl; notify=false); vec(b.coords.v))
  end

  # Faddeeva function against SpecialFunctions
  m = 0.0
  for x in range(0, 14, length=57), y in vcat(0.0, 1e-8, range(0.05, 14, length=56))
    wx, wy = BeamTracking.bb_faddeeva(x, y, Float64)
    ww = BeamTracking.SpecialFunctions.erfcx(-im*complex(x, y))
    m = max(m, abs(complex(wx, wy) - ww)/abs(ww))
  end
  @test m < 1e-13
  # Float32, also next to the region boundary (the series start underflowed there)
  m = 0.0
  for x in range(0, 14, length=57), y in vcat(0.0, 1e-4, range(0.05, 14, length=56), 5.5 .- 10 .^ range(-7, -1, length=7))
    wx, wy = BeamTracking.bb_faddeeva(Float32(x), Float32(y), Float32)
    ww = BeamTracking.SpecialFunctions.erfcx(-im*complex(Float64(Float32(x)), Float64(Float32(y))))
    m = max(m, abs(complex(Float64(wx), Float64(wy)) - ww)/abs(ww))
  end
  @test m < 1e-5
  # Derivatives on the axes (TPS/Dual closed orbit at x = y = 0): the y-derivative of gy is the
  # linear focusing 1/(sy (sx + sy)); the exact real-axis branch of w(z) once dropped it
  gy0(y) = BeamTracking.bb_field(0.0, y, (95e-6)^2, (8.5e-6)^2, Float64)[2]
  @test ForwardDiff.derivative(gy0, 0.0) ≈ 1/(8.5e-6*(95e-6 + 8.5e-6)) rtol=1e-12
  gx0(x) = BeamTracking.bb_field(x, 0.0, (95e-6)^2, (8.5e-6)^2, Float64)[1]
  @test ForwardDiff.derivative(gx0, 0.0) ≈ 1/(95e-6*(95e-6 + 8.5e-6)) rtol=1e-12

  # G = (1/2) dg/dx (potential derivative with respect to the variance)
  F(p) = collect(BeamTracking.bb_field(p[1], p[2], p[3], p[4], Float64))
  p = [3e-5, -4e-6, (95e-6)^2, (8.5e-6)^2]
  J = ForwardDiff.jacobian(F, p)
  @test F(p)[3] ≈ J[1,1]/2 rtol=1e-11
  @test F(p)[4] ≈ J[2,2]/2 rtol=1e-11
  @test J[1,3] ≈ J[3,1] rtol=1e-11

  # Linear kick
  gamma = sqrt(1 + (pc/510998.95069)^2)
  c = 2*strong.n_particle_strong*2.8179403205e-15/gamma/(strong.sig_x_strong + strong.sig_y_strong)
  f = emap(; strong..., beta_x_strong=0.0, beta_y_strong=0.0)
  @test f([1e-9, 0, 0, 0, 0, 0])[2] ≈ -c/strong.sig_x_strong*1e-9 rtol=1e-6
  @test f([0, 0, 1e-9, 0, 0, 0])[4] ≈ -c/strong.sig_y_strong*1e-9 rtol=1e-6

  # Symplectic with hourglass, slices, crossing angle and both crabs; negative control: the map
  # with the hourglass energy term dropped (Fz = 0) is not
  Om = [0 1 0 0 0 0; -1 0 0 0 0 0; 0 0 0 1 0 0; 0 0 -1 0 0 0; 0 0 0 0 0 1; 0 0 0 0 -1 0]
  u0 = [3e-5, 2e-6, -4e-6, 1e-6, 0.03, 5e-4]
  f = emap(; strong..., n_slice_strong=5, half_crossing_angle=0.0125, crab_freq_strong=197e6,
           crab_ratio_weak=1.0, crab_freq_weak=394e6)
  J = ForwardDiff.jacobian(f, u0)
  @test maximum(abs.(transpose(J)*Om*J - Om)) < 1e-12

  # Zero strength: boost, weak crab and their inverses are the identity
  f = emap(; strong..., charge_strong=0.0, n_slice_strong=5, half_crossing_angle=0.0125,
           crab_ratio_weak=1.0, crab_freq_weak=394e6)
  @test maximum(abs.(f(u0) .- u0)) < 1e-17

  # Slice positions: centroids (default) and medians (Bmad)
  @test BeamTracking.beambeam_slice_centroids(1, 0.06) == [0.0]
  zc = BeamTracking.beambeam_slice_centroids(5, 1.0)
  @test zc ≈ -reverse(zc) atol=1e-15
  @test sum(zc) ≈ 0 atol=1e-14
  @test zc[1] ≈ 5*exp(-0.8416212335729143^2/2)/sqrt(2pi) rtol=1e-12
  @test BeamTracking.beambeam_slice_centroids(2, 1.0, 1) ≈ [0.6744897501960817, -0.6744897501960817] rtol=1e-12

  # Explicit SIMD and scalar paths, and a lost particle stays as it was
  Random.seed!(3)
  v0 = randn(37, 6) .* [1e-4 1e-5 1e-5 1e-6 1e-3 1e-4]
  bl = Beamline([BeamBeam(; strong..., n_slice_strong=3, half_crossing_angle=0.0125, crab_ratio_weak=1.0)];
                species_ref=Species("electron"), pc_ref=pc)
  b1 = Bunch(v=copy(v0), species=Species("electron"), p_over_q_ref=bl.p_over_q_ref)
  b2 = Bunch(v=copy(v0), species=Species("electron"), p_over_q_ref=bl.p_over_q_ref)
  track!(b1, bl; notify=false)
  track!(b2, bl; notify=false, use_explicit_SIMD=false)
  @test maximum(abs.(b1.coords.v .- b2.coords.v)) < 1e-15
  st = fill(STATE_ALIVE, 37); st[5] = STATE_LOST
  b3 = Bunch(v=copy(v0), state=st, species=Species("electron"), p_over_q_ref=bl.p_over_q_ref)
  track!(b3, bl; notify=false)
  @test b3.coords.v[5, :] == v0[5, :]
  @test b3.coords.v[6, :] == b1.coords.v[6, :]

  # Errors
  @test_throws ErrorException track!(Bunch(v=copy(v0), species=Species("electron"), p_over_q_ref=bl.p_over_q_ref),
                                     Beamline([BeamBeam(; L=1.0, strong...)]; species_ref=Species("electron"), pc_ref=pc); notify=false)
end
