package com.amasp.loss;

import com.amasp.math.Matrix;

public class MeanSquaredError implements LossFunction {
    // ((a - y)^2) / n
    public double calculate(Matrix predictions, Matrix targets) {
        validate(predictions, targets);
        double sum = 0.0;
        int totalElements = predictions.getRows() * predictions.getCols();
        double error = 0.0;
        for(int i = 0; i < predictions.getRows(); i++) {
            for(int j = 0; j < predictions.getCols(); j++) {
                error = predictions.get(i, j) - targets.get(i, j);
                sum += error * error;
            }
        }
        return sum / totalElements;
    }
    // d[((a - y)^2) / n]/a = (2*(a-y))/n
    public Matrix derivative(Matrix predictions, Matrix targets) {
        validate(predictions, targets);
        int rows = predictions.getRows();
        int cols = predictions.getCols();
        int totalElements = rows * cols;

        double[][] result = new double[rows][cols];
        for(int i = 0; i < rows; i++) {
            for(int j = 0; j < cols; j++) {
                result[i][j] = 2.0 * (predictions.get(i, j) - targets.get(i, j))/totalElements;
            }
        }

        return new Matrix(result);
    }

    private void validate(Matrix predictions, Matrix targets) {
        if(predictions == null || targets == null) {
            throw new IllegalArgumentException("Matrices can't be null.");
        }
        if(predictions.getRows() != targets.getRows() || predictions.getCols() != targets.getCols()) {
            throw new IllegalArgumentException("Matrices dimensions do not match.");
        }
    }
}
