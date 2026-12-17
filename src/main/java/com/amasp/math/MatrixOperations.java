package com.amasp.math;

public final class MatrixOperations {
    public static Matrix add(Matrix m1, Matrix m2) {
        validate(m1, m2);
        double[][] result = new double[m1.getRows()][m1.getCols()];
        for(int row = 0; row < m1.getRows(); row++){
            for(int col = 0; col < m1.getCols(); col++){
                result[row][col] = m1.get(row, col) + m2.get(row, col);
            }
        }

        return new Matrix(result);
    }

    public static Matrix subtract(Matrix m1, Matrix m2) {
        validate(m1, m2);
        double[][] result = new double[m1.getRows()][m1.getCols()];
        for(int row = 0; row < m1.getRows(); row++){
            for(int col = 0; col < m1.getCols(); col++){
                result[row][col] = m1.get(row, col) - m2.get(row, col);
            }
        }

        return new  Matrix(result);
    }

    public static Matrix transpose(Matrix m1) {
        validateNotNull(m1);
        double[][] result = new double[m1.getCols()][m1.getRows()];
        for(int row = 0; row < m1.getRows(); row++){
            for(int col = 0; col < m1.getCols(); col++){
                result[col][row] = m1.get(row, col);
            }
        }
        return new Matrix(result);
    }

    public static Matrix multiply(Matrix m1, Matrix m2) {
        validateNotNull(m1);
        validateNotNull(m2);
        if(m1.getCols() != m2.getRows()){
            throw new IllegalArgumentException("Matrix dimensions do not match");
        }
        double[][] result = new double[m1.getRows()][m2.getCols()];

        for (int i = 0; i < m1.getRows(); i++) {
            for (int k = 0; k < m1.getCols(); k++) {
                double aVal = m1.get(i, k);
                for (int j = 0; j < m2.getCols(); j++) {
                    result[i][j] += aVal * m2.get(k, j);
                }
            }
        }

        return new Matrix(result);
    }

    public static Matrix scale(Matrix m1, double scalar) {
        validateNotNull(m1);
        double[][] result = new double[m1.getRows()][m1.getCols()];
        for(int row = 0; row < m1.getRows(); row++){
            for(int col = 0; col < m1.getCols(); col++){
                result[row][col] = m1.get(row, col) * scalar;
            }
        }
        return new Matrix(result);
    }

    public static Matrix elementWiseMultiply(Matrix m1, Matrix m2) {
        validate(m1, m2);
        double[][] result = new double[m1.getRows()][m1.getCols()];
        for(int row = 0; row < m1.getRows(); row++){
            for(int col = 0; col < m1.getCols(); col++){
                result[row][col] = m1.get(row, col) * m2.get(row, col);
            }
        }
        return new Matrix(result);
    }

    public static double sum(Matrix m1) {
        validateNotNull(m1);
        double sum = 0;
        for(int i = 0; i < m1.getRows(); i++){
            for(int j = 0; j < m1.getCols(); j++){
                sum += m1.get(i, j);
            }
        }
        return sum;
    }

    private static void validate(Matrix m1, Matrix m2) {
        validateNotNull(m1);
        validateNotNull(m2);
        if (m1.getCols() != m2.getCols() || m1.getRows() != m2.getRows()){
            throw new IllegalArgumentException("Matrix Dimensions do not match");
        }
    }

    private static void validateNotNull(Matrix m1){
        if(m1 == null){
            throw new IllegalArgumentException("Matrix cannot be null");
        }
    }
}
