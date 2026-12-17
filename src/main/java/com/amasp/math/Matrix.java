package com.amasp.math;

public class Matrix {
    private double[][] data;
    public Matrix(double[][] data){
        if(data == null || data.length == 0){
            throw new IllegalArgumentException("data is null");
        }
        this.data = new double[data.length][];
        for (int i = 0; i < data.length; i++) {
            this.data[i] = data[i].clone();
        }
    }

    public int getRows() {
        return data.length;
    }
    public int getCols() {
        return data[0].length;
    }

    public double get(int row, int col){
        return data[row][col];
    }

    public double[][] getData() {
        return data;
    }
}
