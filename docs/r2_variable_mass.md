# R2 variable-mass implementation

The deployed rope is an open material system. The added term is a structural
rope momentum flux, derived from the momentum balance rather than from a
fixed-mass Lagrange equation. For free node i the implemented balance is

    (m_i + m_a,i) dv_i/dt = F_i + dm_i/dt (u_in - v_i).

Here F_i is the existing resultant of tension, submerged weight, hydrodynamic
loads and damping. For the growing top segment g,

    q = d l0_g/dt = (l0_target - l0_initial) / T_grow,
    dm_g/dt = rho_c A q,
    u_in = v_top + q e_g.

The existing equal endpoint lumping gives dm_i/dt = 0.5 rho_c A q at either
endpoint. The upper endpoint is prescribed: its contribution belongs to the
support reaction, and it is not accelerated as a free node. The adjacent free
node receives its half of the material flux. All other nodes have zero material
mass rate in this discretization. The flux is zero outside the growth interval
and after the target event freezes the growing segment.

The added mass is evaluated by the existing Morison model as an instantaneous
inertial contribution; it is not treated as inflowing rope material. The present
change does not introduce d(m_a v)/dt or assert that the discrete added mass is
constant during segment growth. A constant coefficient does not imply constant
nodal added mass when the represented length changes.

## Existing payout-speed convention

The historical code sets T_grow = l0_target / release_speed. Consequently q is
release_speed * (1 - l0_initial/l0_target), rather than exactly release_speed.
The R2 EOM uses the derivative of the actual implemented length schedule, so
the mass-rate and momentum terms are internally consistent. This convention
has been retained in the controlled reruns. Changing T_grow to make the
nominal speed exact is a separate model change and would require rerunning
and relabeling those results. The actual rates appear in
results/r2_recomputed/configuration_audit.csv.

## Node insertion

Node insertion partitions the existing top segment; it does not instantaneously
add structural mass. After the original position/velocity interpolation:

    delta_v = (P_before - P_interpolated) / (m_1 + m_2).

The common correction delta_v is applied only to the two free nodes adjacent
to the inserted point. The prescribed top velocity is retained. Thus total
discrete structural mass and linear momentum are preserved across remapping.
This is a particular conservative discrete transfer rule, not a proof of
conservation of kinetic energy, angular momentum, or the continuum solution.
Energy jumps remain a separately reported numerical diagnostic.

## Switches and reproducibility

Both rope_mass_flux_enabled and conservative_node_remap_enabled default to
True. Setting both to False provides the historical EOM/remapping behavior
within the current repository. It does not restore a different historical
repository version or guarantee reproduction of an archived manuscript table.

Numerical tests cover the flux expression, agreement with finite-difference
nodal mass growth, stopping the flux, and mass/three-dimensional linear-momentum
conservation at insertion. Successful tests verify these implementation
properties; mesh convergence and external model validation remain separate.

A reduced three-dimensional inflow test also compares the implemented force
against the analytical solution with constant external force F, constant inlet
velocity u and constant material mass rate mu:

    v(t) = [m(0) v(0) + (F + mu u) t] / [m(0) + mu t].

This verifies the open-system momentum balance without hydrodynamic added mass;
it is not a separate validation of the complete cable hydrodynamics.

Reruns and new figures are isolated in results/r2_recomputed. See
R2_RECOMPUTATION_REPORT.md there for configurations, limitations and the
manuscript figures/tables affected. No manuscript DOCX files are changed.
