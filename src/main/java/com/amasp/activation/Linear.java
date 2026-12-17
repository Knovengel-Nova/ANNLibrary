package com.amasp.activation;

public class Linear implements ActivationFunction {

    @Override
    public double activate(double x) {
        return x;
    }

    @Override
    public double derivative(double x) {
        return 1;
    }

    @Override
    public String name() {
        return "Activation Function: Linear";
    }
}
