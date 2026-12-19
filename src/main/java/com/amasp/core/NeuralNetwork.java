package com.amasp.core;

import com.amasp.math.Matrix;

import java.util.List;

public class NeuralNetwork {
    private final List<Layer> layers;

    public NeuralNetwork(List<Layer> layers) {
        if(layers == null || layers.isEmpty()){
            throw new IllegalArgumentException("[NeuralNetwork]: layers cannot be null or empty]");
        }

        for (int i = 0; i < layers.size() - 1; i++) {
            if (layers.get(i).getOutputSize() !=
                    layers.get(i + 1).getInputSize()) {
                throw new IllegalArgumentException(
                        "Incompatible dimensions between layers " + i + " and " + (i + 1)
                );
            }
        }
        this.layers = List.copyOf(layers);
    }

    public Matrix forward(Matrix input){
        if(input == null){
            throw new IllegalArgumentException("Input Matrix is null");
        }
        if (input.getRows() != getInputSize() || input.getCols() != 1) {
            throw new IllegalArgumentException("Invalid network input dimensions");
        }
        Matrix output = input;
        for (Layer layer : layers) {
            output = layer.forward(output);
        }
        return output;
    }

    public Matrix backward(Matrix outputGradient){
        if (outputGradient == null ||
                outputGradient.getRows() != getOutputSize() ||
                outputGradient.getCols() != 1) {
            throw new IllegalArgumentException("Invalid output gradient");
        }

        Matrix gradient = outputGradient;

        for (int i = layers.size() - 1; i >= 0; i--) {
            gradient = layers.get(i).backward(gradient);
        }

        return gradient;
    }

    public void updateParameters(double learningRate) {
        for (Layer layer : layers) {
            layer.updateParameters(learningRate);
        }
    }

    public int getLayerCount(){
        return layers.size();
    }
    public int getInputSize(){
        return layers.get(0).getInputSize();
    }
    public int getOutputSize(){
        return layers.get(layers.size()-1).getOutputSize();
    }
}
