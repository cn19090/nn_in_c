#ifndef MATRIX2D_H
#define MATRIX2D_H

#define MATRIX2D_COMPLETION
#include "utils.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdbool.h>
#include <assert.h>
#define MALLOC malloc
#define FREE free
#define DATA_TYPE float
#define MEMSET memset

#define MAT2D_POS(mat, m, n) mat.data[m * mat.stride + n]
/**
 * @brief matrix structure that describe a specified memory block as a matrix based with column.
 *
 */
typedef struct Mat2D
{
    int rows;
    int cols;
    int stride;
    DATA_TYPE *data;
} Mat2D;
/**
 * @brief alloc a matrix with contineous memory
 *
 * @param rows
 * @param cols
 * @return Mat2D
 */
Mat2D mat2d_alloc(int rows, int cols);

/**
 * @brief free memory block pointed by the given matrix
 *
 * @param mat
 */
void mat2d_free(Mat2D mat);

/**
 * @brief alloc a new matrix with the same shape with the given matrix
 *
 * @param mat
 * @return Mat2D
 */
Mat2D mat2d_like(Mat2D mat);

/**
 * @brief get a copy of given matrix with contineous memory
 *
 * @param mat
 * @return Mat2D
 */
Mat2D mat2d_copy(Mat2D mat);

/**
 * @brief transfer data from dst matrix to src matrix without change the shape and stride of the src matrix
 *
 * @param dst
 * @param src
 */
void mat2d_transfer(Mat2D dst, Mat2D src);

/**
 * @brief transpose the given matrix
 *
 * @param mat
 * @return Mat2D
 */
Mat2D mat2d_t(Mat2D mat);

/**
 * @brief randomize a matrix
 *
 * @param mat
 * @return Mat2D
 */
void mat2d_rand(Mat2D mat, DATA_TYPE low, DATA_TYPE high);
/**
 * @brief fill a matrix with the value of one
 *
 * @param mat
 */
void mat2d_ones(Mat2D mat);
/**
 * @brief get unit matrix with specifed size
 *
 * @param size
 * @return Mat2D
 */
void mat2d_unit(Mat2D mat, int size);

/**
 * @brief get the slice of the given mat with specified start position and rows and cols
 *
 * @param mat
 * @param startM
 * @param startN
 * @param m
 * @param n
 * @return Mat2D
 */
Mat2D mat2d_slice(Mat2D mat, int startM, int startN, int m, int n);
/**
 * @brief fill a matrix with the input value
 *
 * @param mat
 * @param value
 */
void mat2d_fill(Mat2D mat, float value);
/**
 * @brief add two input matrix with same shape and save the resuult into given dst matrix
 *
 * @param dst
 * @param a
 * @param b
 */
void mat2d_add(Mat2D dst, Mat2D a, Mat2D b);

/**
 * @brief num add for matrix
 *
 * @param dst
 * @param a
 */
void mat2d_num_add(Mat2D dst, float a);

/**
 * @brief substract two input matrix with same shape and save the resuult into given dst matrix
 *
 * @param dst
 * @param a
 * @param b
 */
void mat2d_sub(Mat2D dst, Mat2D a, Mat2D b);

/**
 * @brief  num multiply for matrix
 *
 * @param dst
 * @param to_mul
 */
void mat2d_num_mul(Mat2D dst, float to_mul);

/**
 * @brief mltiply to given matrix iteratively and put the result value into specified dst matrix
 *
 * @param dst
 * @param a
 * @param b
 */
void mat2d_iter_mul(Mat2D dst, Mat2D a, Mat2D b);

/**
 * @brief num division for matrix
 *
 * @param dst
 * @param to_divi
 */
void mat2d_num_division(Mat2D dst, float to_divi);

/**
 * @brief get the average of all elements in matrix
 *
 * @param mat
 * @return float average
 */
float mat2d_average(Mat2D mat);

/**
 * @brief get the Standard deviation of all elements in matrix
 *
 * @param mat
 * @return float Standard deviation
 */
float mat2d_standard_deviation(Mat2D mat);

/**
 * @brief do z-score normalization to given matrix. behave as (mat-average(mat))/statard_deviation(mat)
 *
 * @param mat
 */
void mat2d_zscore(Mat2D mat);

/**
 * @brief do matrix dot operation with given two matrix and save the results into specified matrix
 *
 * @param dst specified matrix to save the result
 * @param a left
 * @param b right
 */
void mat2d_dot(Mat2D dst, Mat2D a, Mat2D b);

/**
 * @brief do specified compute operation with every element in given matrix iteratively.
 *
 * @param dst
 * @param compute
 */
void mat2d_map(Mat2D dst, float (*compute)(DATA_TYPE x));

/**
 * @brief get the size of the memory block which is pointed by given matrix in bytes
 *
 * @param mat
 * @return long
 */
long mat2d_size_in_byte(Mat2D mat);

Mat2D mat2d_reshape(Mat2D dst, int rows, int cols);
/**
 * @brief print the given matrix with good format
 *
 * @param mat
 * @param name
 */
void mat2d_print(Mat2D mat, const char *name);

#define MAT_PRINT(m) mat2d_print(m, #m)

#ifdef MATRIX2D_COMPLETION

Mat2D mat2d_alloc(int rows, int cols)
{
    Mat2D mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.stride = cols;
    mat.data = (DATA_TYPE *)MALLOC(rows * cols * sizeof(DATA_TYPE));
    MEMSET(mat.data, 0, rows * cols * sizeof(DATA_TYPE));
    return mat;
}

void mat2d_free(Mat2D mat)
{
    FREE(mat.data);
}

Mat2D mat2d_like(Mat2D mat)
{
    return mat2d_alloc(mat.rows, mat.cols);
}

Mat2D mat2d_copy(Mat2D mat)
{
    Mat2D res = mat2d_like(mat);
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            MAT2D_POS(res, m, n) = MAT2D_POS(mat, m, n);
        }
    }
    return res;
}

void mat2d_transfer(Mat2D dst, Mat2D src)
{
    assert(dst.rows == src.rows && dst.cols == src.cols);
    for (int m = 0; m < dst.rows; m++)
    {
        for (int n = 0; n < dst.cols; n++)
        {
            MAT2D_POS(dst, m, n) = MAT2D_POS(src, m, n);
        }
    }
}

Mat2D mat2d_t(Mat2D mat)
{
    Mat2D t = mat2d_alloc(mat.cols, mat.rows);
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            MAT2D_POS(t, n, m) = MAT2D_POS(mat, m, n);
        }
    }
    return t;
}

void mat2d_rand(Mat2D mat, DATA_TYPE low, DATA_TYPE high)
{
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            MAT2D_POS(mat, m, n) = randf();
        }
    }
}

void mat2d_ones(Mat2D mat)
{
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            MAT2D_POS(mat, m, n) = 1;
        }
    }
}

void mat2d_unit(Mat2D mat, int size)
{
    assert(mat.rows >= size && mat.cols >= size);
    mat2d_fill(mat2d_slice(mat, 0, 0, size, size), 0);
    for (int i = 0; i < size; i++)
    {
        MAT2D_POS(mat, i, i) = 1;
    }
}

void mat2d_fill(Mat2D mat, float value)
{
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            MAT2D_POS(mat, m, n) = value;
        }
    }
}

Mat2D mat2d_slice(Mat2D mat, int startM, int startN, int m, int n)
{
    // MAT_PRINT(mat);
    // printf("%d\t%d\t%d\t%d\t%d\t%d\t\n", mat.rows, mat.cols, startM, startN, m, n);
    assert(mat.rows >= startM + m);
    assert(mat.cols >= startN + n);
    Mat2D res_mat = {.rows = m, .cols = n, .stride = mat.stride, .data = &MAT2D_POS(mat, startM, startN)};
    return res_mat;
}

void mat2d_add(Mat2D dst, Mat2D a, Mat2D b)
{
    assert(a.rows == b.rows && a.cols == b.cols && dst.rows == a.rows && dst.cols == a.cols);
    for (int m = 0; m < a.rows; m++)
    {
        for (int n = 0; n < a.cols; n++)
        {
            MAT2D_POS(dst, m, n) = MAT2D_POS(a, m, n) + MAT2D_POS(b, m, n);
        }
    }
}

void mat2d_num_add(Mat2D dst, float a)
{
    for (int m = 0; m < dst.rows; m++)
    {
        for (int n = 0; n < dst.cols; n++)
        {
            MAT2D_POS(dst, m, n) += a;
        }
    }
}

void mat2d_sub(Mat2D dst, Mat2D a, Mat2D b)
{
    assert(a.rows == b.rows);
    assert(a.cols == b.cols);
    assert(dst.rows == a.rows);
    assert(dst.cols == a.cols);
    for (int m = 0; m < a.rows; m++)
    {
        for (int n = 0; n < a.cols; n++)
        {
            MAT2D_POS(dst, m, n) = MAT2D_POS(a, m, n) - MAT2D_POS(b, m, n);
        }
    }
}
void mat2d_num_mul(Mat2D dst, float to_mul)
{
    for (int m = 0; m < dst.rows; m++)
    {
        for (int n = 0; n < dst.cols; n++)
        {
            MAT2D_POS(dst, m, n) = MAT2D_POS(dst, m, n) * to_mul;
        }
    }
}

void mat2d_iter_mul(Mat2D dst, Mat2D a, Mat2D b)
{
    assert(dst.cols == a.cols);
    assert(dst.rows == a.rows);
    assert(a.rows == b.rows);
    assert(a.cols == b.cols);

    for (int m = 0; m < dst.rows; m++)
    {
        for (int n = 0; n < dst.cols; n++)
        {
            MAT2D_POS(dst, m, n) = MAT2D_POS(a, m, n) * MAT2D_POS(b, m, n);
        }
    }
}

void mat2d_num_division(Mat2D dst, float to_divi)
{
    assert(to_divi != 0);
    for (int m = 0; m < dst.rows; m++)
    {
        for (int n = 0; n < dst.cols; n++)
        {
            MAT2D_POS(dst, m, n) = MAT2D_POS(dst, m, n) / to_divi;
        }
    }
}

float mat2d_average(Mat2D mat)
{
    float result = 0;
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            result += MAT2D_POS(mat, m, n);
        }
    }
    result /= (mat.rows * mat.cols);
    return result;
}

float mat2d_standard_deviation(Mat2D mat)
{
    float ave = mat2d_average(mat);
    float result = 0;
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            float b = (MAT2D_POS(mat, m, n) - ave);
            result += b * b;
        }
    }
    result /= (mat.rows * mat.cols);
    result = sqrt(result);
    return result;
}

void mat2d_zscore(Mat2D mat)
{
    float mu = mat2d_average(mat);
    float sigma = mat2d_standard_deviation(mat);
    if (sigma == 0.f)
    {
        sigma += 0.00000001;
    }
    // printf("zscore:%f\t%f\n", mu, sigma);
    for (int m = 0; m < mat.rows; m++)
    {
        for (int n = 0; n < mat.cols; n++)
        {
            MAT2D_POS(mat, m, n) = (MAT2D_POS(mat, m, n) - mu) / sigma;
        }
    }
}

void mat2d_dot(Mat2D dst, Mat2D a, Mat2D b)
{
    // MAT_PRINT(a);
    // MAT_PRINT(b);

    assert(dst.rows == a.rows);
    assert(dst.cols == b.cols);
    assert(a.cols == b.rows);

    for (int m = 0; m < dst.rows; m++)
    {
        for (int n = 0; n < dst.cols; n++)
        {
            MAT2D_POS(dst, m, n) = 0;

            for (int i = 0; i < a.cols; i++)
            {
                MAT2D_POS(dst, m, n) += MAT2D_POS(a, m, i) * MAT2D_POS(b, i, n);
            }
        }
    }
}

void mat2d_map(Mat2D dst, float (*compute)(DATA_TYPE x))
{
    for (int m = 0; m < dst.rows; m++)
    {
        for (int n = 0; n < dst.cols; n++)
        {
            MAT2D_POS(dst, m, n) = compute(MAT2D_POS(dst, m, n));
        }
    }
}

long mat2d_size_in_byte(Mat2D mat)
{
    return mat.rows * mat.stride * sizeof(DATA_TYPE);
}

void mat2d_print(Mat2D mat, const char *name)
{
    printf("%s=[\n", name);
    for (int m = 0; m < mat.rows; m++)
    {

        for (int n = 0; n < mat.cols; n++)
        {
            printf("%f\t", MAT2D_POS(mat, m, n));
        }
        printf("\n");
    }
    printf("]\n");
}

#endif // MATRIX2D_COMPLETION
#endif // !MATRIX2D_H
