package com.amasp.core;

import com.amasp.activation.ActivationFunction;
import com.amasp.initialization.Initializer;
import com.amasp.math.Matrix;
import com.amasp.math.MatrixOperations;

public class DenseLayer implements Layer {

    private final int inputSize;
    private final int outputSize;

    private final Matrix weights;
    private final Matrix biases;

    private final ActivationFunction activationFunction;

    public DenseLayer(int inputSize,
                      int outputSize,
                      Matrix weights,
                      Matrix biases,
                      ActivationFunction activationFunction) {
        if(inputSize < 1 || outputSize < 1){
            throw new IllegalArgumentException("inputSize or outputSize must be greater than 0");
        }
        if(weights == null || biases == null){
            throw new IllegalArgumentException("weights or biases must not be null");
        }
        if(weights.getRows() != outputSize || weights.getCols() != inputSize){
            throw new IllegalArgumentException("weights dimensions imperfect");
        }
        if (biases.getRows() != outputSize || biases.getCols() != 1) {
            throw new IllegalArgumentException("Invalid biases dimensions");
        }
        if(activationFunction == null){
            throw new IllegalArgumentException("activationFunction must not be null");
        }
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.weights = weights;
        this.biases = biases;
        this.activationFunction = activationFunction;
    }

    public DenseLayer(int inputSize,
                      int outputSize,
                      ActivationFunction activationFunction,
                      Initializer initializer) {
        this(inputSize,
                outputSize,
                initializer.initialize(outputSize, inputSize),
                new Matrix(new double[outputSize][1]),
                activationFunction);
    }

    @Override
    public Matrix forward(Matrix input) {
        if (input == null || input.getRows() != inputSize || input.getCols() != 1) {
            throw new IllegalArgumentException("Invalid input dimensions");
        }
        Matrix z = MatrixOperations.add(
                MatrixOperations.multiply(weights, input),
                biases
        );

        double result[][] = new double[z.getRows()][z.getCols()];
        for(int i = 0; i < z.getRows(); i++){
            for(int j = 0; j < z.getCols(); j++){
                result[i][j] = activationFunction.activate(z.get(i, j));
            }
        }
        return new Matrix(result);
    }

    @Override
    public Matrix backward(Matrix matrix) {
        return null;
    }

    @Override
    public int getInputSize() {
        return inputSize;
    }

    @Override
    public int getOutputSize() {
        return outputSize;
    }
}
