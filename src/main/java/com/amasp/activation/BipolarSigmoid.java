package com.amasp.activation;

public class BipolarSigmoid implements ActivationFunction {

    @Override
    public double activate(double x) {
        return (1 - Math.exp(-x))/(1 +  Math.exp(-x));
    }

    @Override
    public double derivative(double x) {
        double sigmoid = activate(x);
        return 0.5*(1 + sigmoid)*(1 - sigmoid);
    }

    @Override
    public String name() {
        return "Activation Function: Bipolar Sigmoid";
    }
}
