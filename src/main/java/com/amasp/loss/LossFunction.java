package com.amasp.loss;

import com.amasp.math.Matrix;

public interface LossFunction {
    double calculate(Matrix predictions, Matrix targets);
    Matrix derivative(Matrix predictions, Matrix targets);
}
