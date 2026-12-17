package com.amasp.initialization;

import com.amasp.math.Matrix;

import java.util.Random;

public class RandomInitializer implements Initializer {

    private final Random random;
    private final double min;
    private final double max;

    public RandomInitializer(){
        this(-1.0, 1.0);
    }

    public RandomInitializer(double min, double max){
        this(min, max, new Random());
    }

    public RandomInitializer(double min, double max, long seed) {
        this.random = new Random(seed);
        this.min = min;
        this.max = max;
    }

    private RandomInitializer(double min, double max, Random random){
        if(!Double.isFinite(min) || !Double.isFinite(max) || min >=max){
            throw new IllegalArgumentException("Invalid Initialization");
        }
        this.min = min;
        this.max = max;
        this.random = random;
    }

    @Override
    public Matrix initialize(int rows, int cols) {
        if(rows < 1 || cols < 1){
            throw new IllegalArgumentException("Matrix dimensions must be greater than 1");
        }
        double[][] matrix = new double[rows][cols];
        for(int i = 0; i < rows; i++){
            for(int j = 0; j < cols; j++){
                matrix[i][j] = random.nextDouble(min, max);
            }
        }
        return new Matrix(matrix);
    }
}
