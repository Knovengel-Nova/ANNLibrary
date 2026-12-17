package com.amasp.activation;

public interface ActivationFunction {
    double activate(double x);
    double derivative(double x);
    String name();
}
