package com.amasp.core;

import com.amasp.math.Matrix;

import java.util.List;

public class NeuralNetwork {
    private final List<Layer> layers;

    public NeuralNetwork(List<Layer> layers) {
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
