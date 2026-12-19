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

    private Matrix lastInput;
    private Matrix lastZ;

    private Matrix weightGradients;
    private Matrix biasGradients;

    public DenseLayer(int inputSize,
                      int outputSize,
                      Matrix weights,
                      Matrix biases,
                      ActivationFunction activationFunction) {
        if(inputSize < 1 || outputSize < 1){
            throw new IllegalArgumentException("[Dense Layer]: inputSize or outputSize must be greater than 0");
        }
        if(weights == null || biases == null){
            throw new IllegalArgumentException("[Dense Layer]: weights or biases must not be null");
        }
        if(weights.getRows() != outputSize || weights.getCols() != inputSize){
            throw new IllegalArgumentException("[Dense Layer]: weights dimensions imperfect");
        }
        if (biases.getRows() != outputSize || biases.getCols() != 1) {
            throw new IllegalArgumentException("[Dense Layer]: Invalid biases dimensions");
        }
        if(activationFunction == null){
            throw new IllegalArgumentException("[Dense Layer]: activationFunction must not be null");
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
            throw new IllegalArgumentException("[Dense Layer]: Invalid input dimensions");
        }

        lastInput = input;

        lastZ = MatrixOperations.add(
                MatrixOperations.multiply(weights, input),
                biases
        );

        Matrix z = lastZ;

        double[][] result = new double[outputSize][1];

        for(int i = 0; i < outputSize; i++){
            result[i][0] = activationFunction.activate(lastZ.get(i, 0));
        }

        return new Matrix(result);
    }

    @Override
    public Matrix backward(Matrix outputGradient) {
        if(lastInput == null || lastZ == null){
            throw new IllegalArgumentException("[Dense Layer]: Forward pass must be performed before backward pass");
        }

        if(outputGradient == null || outputGradient.getRows() != outputSize || outputGradient.getCols() != 1) {
            throw new IllegalArgumentException("[Dense Layer]: Invalid gradient dimensions");
        }

        // dz = da * f'(z)
        double[][] activationDerivatives = new double[outputSize][1];

        for(int i = 0; i < outputSize; i++){
            activationDerivatives[i][0] = activationFunction.derivative(lastZ.get(i, 0));
        }

        Matrix dZ = MatrixOperations.elementWiseMultiply(outputGradient, new Matrix(activationDerivatives));

        // dW = dZ * transpose(lastIp)
        weightGradients = MatrixOperations.multiply(dZ, MatrixOperations.transpose(lastInput));

        // dB = dZ
        biasGradients = dZ;

        // dA_previous = transpose(W) * dz
        return MatrixOperations.multiply(MatrixOperations.transpose(weights), dZ);
    }

    @Override
    public void updateParameters(double learningRate) {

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
