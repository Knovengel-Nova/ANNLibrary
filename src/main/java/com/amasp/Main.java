package com.amasp;

import com.amasp.activation.Sigmoid;
import com.amasp.core.DenseLayer;
import com.amasp.core.NeuralNetwork;
import com.amasp.initialization.RandomInitializer;
import com.amasp.math.Matrix;

import java.util.List;

public class Main {
    public static void main(String[] args) {
        RandomInitializer initializer = new RandomInitializer(-1, 1, 47L);

        DenseLayer hiddenLayer = new DenseLayer(
                2,
                3,
                new Sigmoid(),
                initializer
        );

        DenseLayer output = new DenseLayer(
                3,
                1,
                new Sigmoid(),
                initializer
        );

        NeuralNetwork network = new NeuralNetwork(List.of(hiddenLayer, output));

        Matrix inputs = new Matrix(
                new double[][]{
                        {0.5},
                        {0.8}
                }
        );

        Matrix predicted = network.forward(inputs);

        System.out.println("Predicted: " + predicted.get(0, 0));    // op: Predicted: 0.42745603375707353
    }
}