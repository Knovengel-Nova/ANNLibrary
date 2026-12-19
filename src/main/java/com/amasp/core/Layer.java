package com.amasp.core;

import com.amasp.math.Matrix;

public interface Layer {
    Matrix forward(Matrix matrix);
    Matrix backward(Matrix outputGradient);
    void updateParameters(double learningRate);


    int getInputSize();
    int getOutputSize();
}
