import numpy as np
import PyMPDATA as pmpd


class ShallowWaterEquationsSolver():

    def __init__(self, *,
                 h_initial: np.array,
                 options: pmpd.Options,
                 u_initial: np.array,
                 params: dict):

        grid_shape = h_initial.shape
        stepper = pmpd.Stepper(options=options, grid=grid_shape)

        kwargs = {
            'boundary_conditions': [pmpd.boundary_conditions.Periodic()
                                    for _ in range(2)],
            'halo': options.n_halo,
        }

        self.g = params["g"]
        self.H0 = params["H_0"]
        self.eps = params["eps"]

        self.dt_over_dx = params["dt"]/params["cell_size"]
        self.g_dt_over_dx = params["g"]*self.dt_over_dx

        fluid_height = pmpd.ScalarField(h_initial, **kwargs)
        self.advector = pmpd.VectorField((
            np.zeros((grid_shape[0] + 1,)),
        ), **kwargs)

        self.momentum_solver = pmpd.Solver(stepper, self.advector)
        self.h_solver = pmpd.Solver(stepper, fluid_height, self.advector),

    @property
    def momentum(self):
        return self.solvers["hu"].advectee.get()

    @property
    def h(self):
        return self.solvers["h"].advectee.get()

    @property
    def u(self):
        return self.advector.get_component(0)

    def _forwardEulerMomentum(self):
        force = self.h*np.gradient(self.h)
        self.momentum -= self.g_dt_over_dx*force

    def _update_courant_numbers(self):
        mask = self.h < self.eps
        velocity = np.where(mask, np.nan, 0.)

        np.divide(self.momentum, self.h, where=mask, out=velocity)

        velocity_at_cell_boundaries = (np.roll(velocity, -1) + velocity)/2

        self.u[1:-1] = self.dt_over_dx*self.velocity_at_cell_boundaries[:1]
        self.u[0] = 0
        self.u[-1] = 0

        assert np.amax(
            np.abs(velocity_at_cell_boundaries*self.dt_over_dx)) <= 1

    def advance(self, eps: float = 1e-7):

        self._update_courant_numbers()

        self.h_solver.advance(n_steps=1)

        self._forwardEulerMomentum()
        self.momentum_solver.advance(n_steps=1)
        self._forwardEulerMomentum()
        return self.h
