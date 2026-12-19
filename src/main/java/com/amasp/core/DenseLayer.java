package com.amasp.core;

import com.amasp.activation.ActivationFunction;
import com.amasp.initialization.Initializer;
import com.amasp.math.Matrix;
import com.amasp.math.MatrixOperations;

public class DenseLayer implements Layer {

    private final int inputSize;
    private final int outputSize;

    private Matrix weights;
    private Matrix biases;

    private final ActivationFunction activationFunction;

    private Matrix lastInput;   // A_Previous
    private Matrix lastZ;       // Z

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

        // Z = W.A_Previous + B
        lastZ = MatrixOperations.add(
                MatrixOperations.multiply(weights, input),
                biases
        );

        double[][] result = new double[outputSize][1];

        // A = AF(Z)
        for(int i = 0; i < outputSize; i++){
            result[i][0] = activationFunction.activate(lastZ.get(i, 0));
        }

        return new Matrix(result);
    }

    /// Performs backpropagation for this dense layer.
    /// @param outputGradient gradient of loss with respect to this layer's activation (dA) eg dA2
    /// @return gradient of loss with respect to this layer's input (dA_previous) eg dA1
    /// calc f'(Z2) = A2*(1 - A2) = f(Z2)*(1 - f(Z2))
    /// calc dZ2 = dA2 . f'(Z2) = dA2 . (f(Z2)*(1 - f(Z2)))
    /// calc weight changes dW2 = dZ2 * Transpose(A1)
    /// calc bias changes dB = dZ2
    /// calc propagation gradient dA1
    @Override
    public Matrix backward(Matrix outputGradient) {
        // output gradient = dA+
        if(lastInput == null || lastZ == null){
            throw new IllegalArgumentException("[Dense Layer]: Forward pass must be performed before backward pass");
        }

        if(outputGradient == null || outputGradient.getRows() != outputSize || outputGradient.getCols() != 1) {
            throw new IllegalArgumentException("[Dense Layer]: Invalid gradient dimensions");
        }

        // f'(z) [eg: a' . (1 - a')]
        double[][] activationDerivatives = new double[outputSize][1];

        for(int i = 0; i < outputSize; i++){
            activationDerivatives[i][0] = activationFunction.derivative(lastZ.get(i, 0));
        }

        // dZ = dA+ . f'(z) : dA+ . (f(z)*(1 - f(z)))
        Matrix dZ = MatrixOperations.elementWiseMultiply(outputGradient, new Matrix(activationDerivatives));

        // weight changes
        // dW = dZ * transpose(lastIp) = dZ * transpose(a)
        weightGradients = MatrixOperations.multiply(dZ, MatrixOperations.transpose(lastInput));

        // dB = dZ
        biasGradients = dZ;

        // dA = transpose(W) * dz
        return MatrixOperations.multiply(MatrixOperations.transpose(weights), dZ);
    }

    @Override
    public void updateParameters(double learningRate) {
        if(!Double.isFinite(learningRate) ||  learningRate <= 0){
            throw new IllegalArgumentException("[Dense Layer]: Invalid Learning Rate");
        }
        if(weightGradients == null || biasGradients == null){
            throw new IllegalArgumentException("[Dense Layer]: Forward pass must be performed before backward pass");
        }

        weights = MatrixOperations.subtract(
                weights,
                MatrixOperations.scale(weightGradients, learningRate)
        );

        biases = MatrixOperations.subtract(
                biases,
                MatrixOperations.scale(biasGradients, learningRate)
        );

        weightGradients = null;
        biasGradients = null;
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
