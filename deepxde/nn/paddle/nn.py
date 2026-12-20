import paddle


class NN(paddle.nn.Layer):
    """Base class for all neural network modules."""

    def __init__(self):
        super().__init__()
        self.regularizer = None
        self.__dict__["_auxiliary_vars"] = None
        self._input_transform = None
        self._output_transform = None

    def __setattr__(self, name, value):
        if name == "auxiliary_vars":
            # Bypass paddle.nn.Layer.__setattr__, which intercepts Tensor
            # assignments before object.__setattr__ and would register them
            # as persistent buffers in self._buffers.
            object.__setattr__(self, name, value)
            return
        super().__setattr__(name, value)

    @property
    def auxiliary_vars(self):
        """Tensors or ndarrays: Any additional variables needed."""
        return self.__dict__.get("_auxiliary_vars", None)

    @auxiliary_vars.setter
    def auxiliary_vars(self, value):
        self.__dict__["_auxiliary_vars"] = value

    def apply_feature_transform(self, transform):
        """Compute the features by appling a transform to the network inputs, i.e.,
        features = transform(inputs). Then, outputs = network(features).
        """
        # TODO: support input transform
        self._input_transform = transform

    def apply_output_transform(self, transform):
        """Apply a transform to the network outputs, i.e.,
        outputs = transform(inputs, outputs).
        """
        # TODO: support output transform
        self._output_transform = transform
