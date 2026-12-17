package com.amasp.core;

import com.amasp.math.Matrix;

public interface Layer {
    Matrix forward(Matrix matrix);
    Matrix backward(Matrix matrix);

    int getInputSize();
    int getOutputSize();
}
