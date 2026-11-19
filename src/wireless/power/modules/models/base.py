from wireless.power.modules.simulation import State, Action

class Model:
    def __call__(self, state: State) -> Action:
        raise NotImplementedError
