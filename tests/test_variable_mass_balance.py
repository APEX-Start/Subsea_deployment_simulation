import numpy as np


def _system():
    from subsea_deployment_simulation.high_fidelity_sim import (
        DEFAULT_CONFIG,
        DynamicWireRopeSystem3D,
    )

    config = DEFAULT_CONFIG.copy()
    config.update(
        N=2,
        L=100.0,
        total_depth=100.0,
        total_segments=2,
        extra_sim_time_after_target=0.0,
        growth_rate_ramp_s=0.0,
        verbose=False,
    )
    return DynamicWireRopeSystem3D(config)


def test_rope_mass_flux_matches_equal_lumped_growth_segment():
    system = _system()
    system.growing_segment_idx = 0
    system.growth_start_time_abs = 0.0
    system.growth_initial_length = 1.0
    system.growth_target_length = 10.0
    system.release_duration = 3.0

    velocity = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    tangent = np.array([[0.0, 0.0, -1.0]])
    force = system._compute_rope_mass_flux_force(velocity, tangent, 1.0)

    payout_speed = 3.0
    mass_rate = system.config['rho_c'] * system.A * payout_speed
    inlet_velocity = velocity[0] + payout_speed * tangent[0]
    expected = mass_rate * (inlet_velocity - velocity[1])
    np.testing.assert_allclose(force[0], 0.0)
    np.testing.assert_allclose(force[1], expected)


def test_recorded_tension_uses_moving_top_boundary_position():
    system = _system()
    initial_top_position = system.top_position_abs(0.0).copy()
    system.top_position_abs = lambda t: initial_top_position + np.array([0.0, 0.0, 0.1 * t])
    system.top_velocity_abs = lambda t: np.array([0.0, 0.0, 0.1])
    state = system.init_state.copy()

    class BlockSolution:
        t = np.array([1.0])
        y = state.reshape(-1, 1)

    system._evaluate_block_history(BlockSolution(), abs_time=0.0, include_first=True)

    expected_positions = state[: 3 * system.config['N']].reshape(-1, 3).copy()
    expected_positions[0] = system.top_position_abs(1.0)
    expected_velocities = state[3 * system.config['N']:].reshape(-1, 3).copy()
    expected_velocities[0] = system.top_velocity_abs(1.0)
    elastic = system._compute_tension(
        *system._compute_segment_vectors(expected_positions), 1.0
    )
    _, _, expected_tension = system._compute_axial_tension_components(
        expected_positions, expected_velocities, 1.0,
        elastic_override=np.linalg.norm(elastic, axis=1),
    )
    np.testing.assert_allclose(system._hist_top_tension[0], expected_tension)
    assert expected_tension[0] > 0.0


def test_growing_element_uses_current_length_stiffness_and_frozen_element_is_anchored():
    system = _system()
    system.growth_target_length = 50.0
    system.growing_segment_idx = 0
    short_length = 1.0
    growing_modulus = system._segment_effective_modulus(0, short_length)
    np.testing.assert_allclose(
        growing_modulus * system.A / short_length,
        system.config['E'] * system.A / short_length,
    )

    system._segment_stiffness_reference_lengths[0] = system.growth_target_length
    system.growing_segment_idx = None
    frozen_modulus = system._segment_effective_modulus(0, 4.383)
    np.testing.assert_allclose(
        frozen_modulus * system.A / 4.383,
        system.config['E'] * system.A / system.growth_target_length,
    )


def test_freezing_interrupted_growth_preserves_current_tension():
    system = _system()
    system.growing_segment_idx = 0
    system.growth_start_time_abs = 0.0
    system.growth_initial_length = 1.0
    system.growth_target_length = 10.0
    system.release_duration = 3.0
    system.l0[0] = system.growth_target_length
    positions = system.init_state[: 3 * system.config['N']].reshape(-1, 3).copy()
    positions[1] = positions[0] + np.array([0.0, 0.0, -5.0])
    system.init_state[: 3 * system.config['N']] = positions.ravel()
    time_s = 1.0
    before = np.linalg.norm(system._compute_tension(
        *system._compute_segment_vectors(positions), time_s
    )[0])

    system._freeze_interrupted_growth_segment(time_s)

    after = np.linalg.norm(system._compute_tension(
        *system._compute_segment_vectors(positions), time_s
    )[0])
    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-9)


def test_node_insertion_preserves_structural_mass_and_total_momentum():
    system = _system()

    positions_before = system.init_state[: 3 * system.config['N']].reshape(-1, 3)
    tension_before = np.linalg.norm(system._compute_tension(
        *system._compute_segment_vectors(positions_before), 0.0
    ), axis=1)[0]
    total_mass_before = np.sum(system._compute_mass(0.0))

    class PreviousSolution:
        y = system.init_state.reshape(-1, 1)

    system.add_new_segment(PreviousSolution(), 0.0)

    positions_after = system.init_state[: 3 * system.config['N']].reshape(-1, 3)
    tension_after = np.linalg.norm(system._compute_tension(
        *system._compute_segment_vectors(positions_after), 0.0
    ), axis=1)

    remap = system.momentum_remaps[-1]
    assert abs(remap['mass_error']) < 1e-10
    assert remap['momentum_error_norm'] < 1e-9
    assert remap['velocity_correction_norm'] > 0.0
    np.testing.assert_allclose(np.sum(system._compute_mass(0.0)), total_mass_before, rtol=0, atol=1e-9)
    np.testing.assert_allclose(tension_after[:2], tension_before, rtol=1e-9, atol=1e-8)

    top_length = system.effective_rest_length(0, 0.0)
    lower_length = system.effective_rest_length(1, 0.0)
    top_stiffness = system._segment_effective_modulus(0, top_length) * system.A / top_length
    lower_stiffness = system._segment_effective_modulus(1, lower_length) * system.A / lower_length
    remapped_stiffness = 1.0 / (1.0 / top_stiffness + 1.0 / lower_stiffness)
    expected_stiffness = system.config['E'] * system.A / system.growth_target_length
    np.testing.assert_allclose(remapped_stiffness, expected_stiffness, rtol=1e-12)


def test_node_insertion_preserves_top_tension_for_a_stretched_completed_segment():
    system = _system()
    target_length = system.growth_target_length
    positions = system.init_state[: 3 * system.config['N']].reshape(-1, 3).copy()
    positions[1] = positions[0] + np.array([0.0, 0.0, -1.08 * target_length])
    system.init_state[: 3 * system.config['N']] = positions.ravel()
    system.l0[0] = target_length
    system.growing_segment_idx = None

    before = np.linalg.norm(system._compute_tension(
        *system._compute_segment_vectors(positions), 0.0
    )[0])

    class PreviousSolution:
        y = system.init_state.reshape(-1, 1)

    system.add_new_segment(PreviousSolution(), 0.0)
    positions_after = system.init_state[: 3 * system.config['N']].reshape(-1, 3)
    tensions_after = np.linalg.norm(system._compute_tension(
        *system._compute_segment_vectors(positions_after), 0.0
    ), axis=1)

    np.testing.assert_allclose(tensions_after[:2], before, rtol=1e-12, atol=1e-9)


def test_node_insertion_preserves_instantaneous_top_tension_with_damping():
    system = _system()
    state = system.init_state.copy()
    n = system.config['N']
    positions = state[: 3 * n].reshape(n, 3).copy()
    velocities = np.array([[0.2, -0.1, 0.3], [-0.5, 0.7, -0.4]])
    state[3 * n:] = velocities.ravel()
    positions[1] = positions[0] + np.array([1.0, 0.5, -49.0])
    state[: 3 * n] = positions.ravel()
    before_components = system._compute_axial_tension_components(
        positions, velocities, 0.0
    )

    class PreviousSolution:
        y = state.reshape(-1, 1)

    system.add_new_segment(PreviousSolution(), 0.0)
    n_after = system.config['N']
    positions_after = system.init_state[: 3 * n_after].reshape(n_after, 3)
    velocities_after = system.init_state[3 * n_after:].reshape(n_after, 3)
    after_components = system._compute_axial_tension_components(
        positions_after, velocities_after, 0.0
    )

    np.testing.assert_allclose(
        after_components[1][0], before_components[1][0], rtol=1e-12, atol=1e-8
    )
    np.testing.assert_allclose(
        after_components[2][0], before_components[2][0], rtol=1e-12, atol=1e-8
    )


def test_remap_tension_correction_preserves_the_local_growth_slope():
    system = _system()
    system._tension_remap_corrections = [(0.0, 1200.0, 2.0)]
    positions0 = system.init_state[: 3 * system.config['N']].reshape(-1, 3).copy()
    velocities = np.zeros_like(positions0)

    def tensions_at(time_s, apply_correction):
        positions = positions0.copy()
        positions[1, 2] -= 0.01 * time_s
        return system._compute_axial_tension_components(
            positions,
            velocities,
            time_s,
            apply_remap_transition=apply_correction,
        )[2][0]

    dt = 0.01
    raw_change = tensions_at(dt, False) - tensions_at(0.0, False)
    corrected_change = tensions_at(dt, True) - tensions_at(0.0, True)
    progress = dt / 2.0
    smoothstep = progress * progress * (3.0 - 2.0 * progress)
    expected_correction_change = -1200.0 * smoothstep
    np.testing.assert_allclose(
        corrected_change - raw_change,
        expected_correction_change,
        rtol=1e-10,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        tensions_at(1.0, True) - tensions_at(1.0, False),
        600.0,
        rtol=0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        tensions_at(2.0, True),
        tensions_at(2.0, False),
        rtol=0,
        atol=1e-9,
    )


def test_release_snapshot_stress_includes_axial_damping_tension():
    system = _system()
    positions = system.init_state[: 3 * system.config['N']].reshape(-1, 3).copy()
    velocities = np.zeros_like(positions)
    velocities[1, 2] = -1.0

    elastic, damping, total = system._compute_axial_tension_components(
        positions, velocities, 0.0
    )
    system._record_release_snapshot(0.0, positions, velocities)

    assert damping[0] > 0.0
    np.testing.assert_allclose(
        system.release_data['stress'][-1], total / system.A, rtol=1e-12
    )
    np.testing.assert_allclose(
        system.release_data['tension'][-1], total, rtol=1e-12
    )
    assert total[0] > elastic[0]


def test_mass_flux_matches_actual_mass_growth_and_stops_after_payout():
    system = _system()
    system.growing_segment_idx = 0
    system.growth_start_time_abs = 0.0
    system.growth_initial_length = 1.0
    system.growth_target_length = 10.0
    system.release_duration = 3.0
    t = 1.0
    epsilon = 1e-5
    nodal_rate = (system._compute_mass(t + epsilon) - system._compute_mass(t - epsilon)) / (2 * epsilon)
    v = np.array([[0.2, -0.1, 0.3], [0.4, 0.5, -1.0]])
    tangent = np.array([[0.0, 0.0, -1.0]])
    inlet = v[0] + 3.0 * tangent[0]
    force = system._compute_rope_mass_flux_force(v, tangent, t)
    np.testing.assert_allclose(force[1], nodal_rate[1] * (inlet - v[1]), rtol=1e-7)
    np.testing.assert_allclose(system._compute_rope_mass_flux_force(v, tangent, 3.0), 0.0)
    system.growing_segment_idx = None
    np.testing.assert_allclose(system._compute_rope_mass_flux_force(v, tangent, t), 0.0)


def test_growth_rate_ramp_is_smooth_and_preserves_total_payout():
    system = _system()
    system.config['growth_rate_ramp_s'] = 2.0
    system.growth_initial_length = 1.0
    system.growth_target_length = 10.0
    system.release_duration = 8.0

    assert system._growth_rate_from_elapsed(0.0) == 0.0
    assert system._growth_rate_from_elapsed(system.release_duration) == 0.0
    assert system._growth_rate_from_elapsed(1e-6) > 0.0
    assert system._growth_rate_from_elapsed(system.release_duration - 1e-6) > 0.0
    elapsed = np.linspace(0.0, system.release_duration, 10001)
    integrated_growth = np.trapz(
        [system._growth_rate_from_elapsed(t) for t in elapsed], elapsed
    )
    np.testing.assert_allclose(
        integrated_growth,
        system.growth_target_length - system.growth_initial_length,
        rtol=1e-8,
    )


def test_tension_transition_defaults_live_in_simulation_core_config():
    from subsea_deployment_simulation.high_fidelity_sim import DEFAULT_CONFIG

    assert DEFAULT_CONFIG['growth_rate_ramp_s'] == 10.0
    assert DEFAULT_CONFIG['initial_dynamic_settle_periods'] == 1.0
    assert DEFAULT_CONFIG['node_remap_tension_transition_s'] == 1.0


def test_remap_conserves_nonzero_three_dimensional_momentum():
    system = _system()
    state = system.init_state.copy()
    state[3 * system.config['N']:] = np.array([[0.3, -0.2, 0.1], [-0.5, 0.7, -0.4]]).ravel()
    old_n = system.config['N']
    old_mass = system._compute_mass(0.0)
    old_p = np.sum(old_mass[:, None] * state[3 * old_n:].reshape(old_n, 3), axis=0)

    class PreviousSolution:
        y = state.reshape(-1, 1)

    system.add_new_segment(PreviousSolution(), 0.0)
    new_n = system.config['N']
    new_p = np.sum(system._compute_mass(0.0)[:, None] * system.init_state[3 * new_n:].reshape(new_n, 3), axis=0)
    np.testing.assert_allclose(new_p, old_p, atol=1e-10)


def test_growing_node_matches_analytical_open_system_momentum_balance():
    """Reduced 3D inflow problem: m(t)v(t) = m(0)v(0) + (F + mdot*u)t."""
    from scipy.integrate import solve_ivp

    system = _system()
    system.growing_segment_idx = 0
    system.growth_start_time_abs = 0.0
    system.growth_initial_length = 1.0
    system.growth_target_length = 10.0
    system.release_duration = 3.0
    support_velocity = np.array([0.2, -0.1, 0.3])
    initial_velocity = np.array([-0.5, 0.7, -0.4])
    tangent = np.array([[-0.2, 0.1, -np.sqrt(0.95)]])
    external_force = np.array([1.0, -2.0, 3.0])
    initial_mass = system._compute_mass(0.0)[1]
    mass_rate = system.config['rho_c'] * system.A * 3.0
    inlet_velocity = support_velocity + 3.0 * tangent[0]

    def acceleration(t, free_velocity):
        velocities = np.vstack([support_velocity, free_velocity])
        flux = system._compute_rope_mass_flux_force(velocities, tangent, t)[1]
        return (external_force + flux) / system._compute_mass(t)[1]

    times = np.linspace(0.0, 2.5, 51)
    solution = solve_ivp(
        acceleration, (times[0], times[-1]), initial_velocity,
        t_eval=times, rtol=1e-10, atol=1e-12,
    )
    expected = (
        initial_mass * initial_velocity[:, None]
        + (external_force + mass_rate * inlet_velocity)[:, None] * times
    ) / (initial_mass + mass_rate * times)
    assert solution.success
    np.testing.assert_allclose(solution.y, expected, rtol=1e-9, atol=1e-10)


def test_exported_tension_uses_the_rest_lengths_at_integration_time():
    original = _system()
    config = original.config.copy()
    config.update(total_segments=3, verbose=False)
    system = type(original)(config)
    solution = system.simulate_dynamic_release(
        t_end=system.release_duration + 2.0, dt_output=2.0
    )
    assert len(np.unique(solution.N_of_t)) > 1
    bundle = system._build_tension_history_bundle(
        solution.t, solution.y, solution.N_of_t, include_segment_details=True
    )
    stress, _, top_stress, _, _ = system._compute_stress_strain_history(
        solution.t, solution.y, solution.N_of_t
    )
    np.testing.assert_allclose(bundle['max_tension_history'], stress * system.A)
    np.testing.assert_allclose(bundle['top_tension_hist'], top_stress * system.A)
