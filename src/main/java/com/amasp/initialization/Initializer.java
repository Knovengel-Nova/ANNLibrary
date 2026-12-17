package com.amasp.initialization;

import com.amasp.math.Matrix;

public interface Initializer {
    Matrix initialize(int rows, int cols);
}
