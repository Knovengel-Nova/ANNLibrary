package com.amasp;

import com.amasp.activation.Sigmoid;
import com.amasp.core.DenseLayer;
import com.amasp.core.NeuralNetwork;
import com.amasp.initialization.RandomInitializer;
import com.amasp.loss.MeanSquaredError;
import com.amasp.math.Matrix;

import java.util.List;

public class Main {
    public static void main(String[] args) {
        double[][] trainingInputs = {
                {12, 0},
                {25, 1},
                {40, 0},
                {55, 2},
                {70, 1},
                {90, 3},
                {110, 5},
                {130, 8},
                {150, 12},
                {180, 6},
                {200, 15},
                {230, 20},
                {85, 12},
                {35, 10},
                {160, 2},
                {65, 7}
        };

        double[][] trainingOutputs = {
                {0},
                {0},
                {0},
                {0},
                {0},
                {0},
                {1},
                {1},
                {1},
                {1},
                {1},
                {1},
                {1},
                {1},
                {0},
                {1}
        };

        double[][] testingInputs = {
                {20, 0},
                {100, 2},
                {45, 15},
                {190, 18}
        };

        double[][] testingOutputs = {
                {0},
                {0},
                {1},
                {1}
        };

        RandomInitializer initializer = new RandomInitializer(-1.0, 1.0, 47L);

        DenseLayer hidden = new DenseLayer(
                2,
                4,
                new Sigmoid(),
                initializer
        );

        DenseLayer output = new DenseLayer(
                4,
                1,
                new Sigmoid(),
                initializer
        );

        NeuralNetwork network = new NeuralNetwork(
                List.of(hidden, output)
        );

        MeanSquaredError loss = new MeanSquaredError();

        double alpha = 0.1;
        int epochs = 20000;


        for (int epoch = 0; epoch < epochs; epoch++) {
            double mseLoss = 0.0;

            for (int j = 0; j < trainingInputs.length; j++) {

                Matrix input = new Matrix(new double[][]{
                        {trainingInputs[j][0] / 230.0},
                        {trainingInputs[j][1] / 20.0}
                });

                Matrix target = new Matrix(new double[][]{
                        {trainingOutputs[j][0]}
                });

                Matrix prediction = network.forward(input);

                mseLoss += loss.calculate(prediction, target);

                Matrix outputGradient = loss.derivative(prediction, target);

                network.backward(outputGradient);
                network.updateParameters(alpha);
            }

            if (epoch % 1000 == 0) {
                System.out.printf(
                        "Epoch: %d | Loss: %.6f%n",
                        epoch,
                        mseLoss / trainingInputs.length
                );
            }
        }

        for(int i=0; i<testingInputs.length; i++) {
            Matrix input = new Matrix(new double[][]{
                    {testingInputs[i][0] / 230.0},
                    {testingInputs[i][1] / 20.0}
            });

            Matrix target = new Matrix(new double[][]{
                    {testingOutputs[i][0]}
            });
            Matrix prediction = network.forward(input);
            System.out.printf(
                    "%.0f %.0f | Expected: %.0f | Predicted: %.6f | Class: %d%n",
                    input.get(0, 0),
                    input.get(1, 0),
                    target.get(0, 0),
                    prediction.get(0, 0),
                    prediction.get(0, 0) >= 0.5 ? 1 : 0
            );
        }
    }
}