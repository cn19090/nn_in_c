#ifndef NN_H
#define NN_H
#define NN_COMPLATION
#include "matrix2d.h"

typedef struct NeuronLayer
{
    Mat2D input;
    Mat2D weights;
    Mat2D bias;
    Mat2D output;
    float wiggle_eipson;
    float learn_rate;
    float (*active_func)(float x);

} NeuronLayer;

typedef struct Shape
{
    int rows;
    int cols;
} Shape;

/**
 * @brief initialize a full connect neuron layer with quantity of neuron unit  and quantity of active of each neuron
 *
 * @param neuron_num quantity of neuron
 * @param active_num_per_neuron quantity of active of each neuron
 * @param active_func active function
 * @return NeuronLayer
 */
NeuronLayer neuron_layer(int neuron_num, int active_num_per_neuron, float (*active_func)(float x));

/**
 * @brief main function of neuron layer. behave as : Y = X @ W + B
 *
 * @param X input value matrix
 * @param W weights matrix
 * @param B biase matrix
 * @return Mat2D output matrix with new alloced memories which need to be released after using.
 */
Mat2D neuron_Y(Mat2D X, Mat2D W, Mat2D B);

/**
 * @brief active function for matrix
 *
 * @param Y matrix to be operated by specified active function
 * @param active_func specified active function pointer
 */
void neuron_A(Mat2D Y, float (*active_func)(float x));

/**
 * @brief loss function. behave as: (A-R)^2
 *
 * @param A output value matrix
 * @param R real vaule
 */
void neuron_LOSS(Mat2D A, Mat2D R);

/**
 * @brief culculate delta for weight matrix to be changed
 *
 * @param layer
 * @param R real value
 * @return Mat2D dw
 */
Mat2D neuron_DW(NeuronLayer *layer, Mat2D R);

/**
 * @brief layer forward
 *
 * @param layer
 */
void neuron_forward(NeuronLayer *layer);

/**
 * @brief simply print specified neuron layer with well format
 *
 * @param layer specified layer
 */
void neuron_print_layer(NeuronLayer layer);

#ifdef NN_COMPLATION
NeuronLayer neuron_layer(int neuron_num, int active_num_per_neuron, float (*active_func)(float x))
{
    NeuronLayer layer;
    layer.learn_rate = 0.1;
    layer.wiggle_eipson = 0.01;
    if (active_func == NULL)
    {
        layer.active_func = sigmoidf;
    }
    else
    {
        layer.active_func = active_func;
    }

    layer.input = mat2d_alloc(1, active_num_per_neuron);
    layer.weights = mat2d_alloc(active_num_per_neuron, neuron_num);
    layer.bias = mat2d_alloc(1, neuron_num);
    layer.output = mat2d_alloc(1, neuron_num);

    mat2d_rand(layer.weights, 0, 1);
    mat2d_rand(layer.bias, 0, 1);

    return layer;
}

Mat2D neuron_Y(Mat2D X, Mat2D W, Mat2D B)
{
    assert(X.cols == W.rows);
    assert(X.rows == B.rows);
    assert(W.cols == B.cols);

    Mat2D result = mat2d_alloc(X.rows, W.cols);
    mat2d_dot(result, X, W);
    mat2d_add(result, result, B);
    return result;
}

void neuron_A(Mat2D Y, float (*active_func)(float x))
{
    mat2d_map(Y, active_func);
}

void neuron_LOSS(Mat2D A, Mat2D R)
{

    mat2d_sub(A, A, R);
    mat2d_map(A, square);
    mat2d_num_division(A, 2);
}

Mat2D neuron_DW(NeuronLayer *layer, Mat2D R)
{
    float l = layer->learn_rate / layer->wiggle_eipson;
    Mat2D d = mat2d_alloc(layer->weights.rows + 1, layer->weights.cols);

    Mat2D dw = mat2d_slice(d, 0, 0, layer->weights.rows, d.cols);
    Mat2D db = mat2d_slice(d, layer->weights.rows, 0, 1, d.cols);

    Mat2D a = neuron_Y(layer->input, layer->weights, layer->bias);
    neuron_A(a, layer->active_func);
    neuron_LOSS(a, R);
    // printf("loss:%f\n", MAT2D_POS(a, 0, 0));

    Mat2D wiggled_weight = mat2d_like(layer->weights);
    Mat2D wiggled_bias = mat2d_copy(layer->bias);
    for (int m = 0; m < layer->weights.rows; m++)
    {
        mat2d_transfer(wiggled_weight, layer->weights);

        for (int n = 0; n < wiggled_weight.cols; n++)
        {
            MAT2D_POS(wiggled_weight, m, n) += layer->wiggle_eipson;
        }

        Mat2D b = neuron_Y(layer->input, wiggled_weight, layer->bias);
        neuron_A(b, layer->active_func);
        neuron_LOSS(b, R);

        Mat2D dw_slice = mat2d_slice(dw, m, 0, 1, dw.cols);

        mat2d_sub(dw_slice, b, a);
        mat2d_num_mul(dw_slice, l);

        mat2d_free(b);
    }

    for (int n = 0; n < db.cols; n++)
    {
        MAT2D_POS(wiggled_bias, 0, n) += layer->wiggle_eipson;
    }

    Mat2D b = neuron_Y(layer->input, layer->weights, wiggled_bias);
    neuron_A(b, layer->active_func);
    neuron_LOSS(b, R);
    mat2d_sub(db, b, a);
    mat2d_num_mul(db, l);

    mat2d_free(b);
    mat2d_free(wiggled_bias);
    mat2d_free(wiggled_weight);
    mat2d_free(a);
    return d;
}

Mat2D neuron_learn(NeuronLayer *layer, Mat2D R)
{
    float l = layer->learn_rate / layer->wiggle_eipson;

    Mat2D bufed_input = mat2d_copy(layer->input);
    Mat2D bufed_weights = mat2d_copy(layer->weights);
    Mat2D bufed_bias = mat2d_copy(layer->bias);

    Mat2D d = mat2d_alloc(layer->weights.rows + 1, layer->weights.cols);

    Mat2D dw = mat2d_slice(d, 0, 0, layer->weights.rows, d.cols);
    Mat2D db = mat2d_slice(d, layer->weights.rows, 0, 1, d.cols);

    Mat2D a = mat2d_copy(layer->output);
    neuron_LOSS(a, R);
    // printf("loss:%f\n", MAT2D_POS(a, 0, 0));

    Mat2D wiggled_weight = mat2d_like(layer->weights);
    Mat2D wiggled_bias = mat2d_copy(layer->bias);

    for (int m = 0; m < layer->weights.rows; m++)
    {
        mat2d_transfer(wiggled_weight, layer->weights);

        for (int n = 0; n < wiggled_weight.cols; n++)
        {
            MAT2D_POS(wiggled_weight, m, n) += layer->wiggle_eipson;
        }

        Mat2D b = neuron_Y(layer->input, wiggled_weight, layer->bias);
        neuron_A(b, layer->active_func);
        neuron_LOSS(b, R);

        Mat2D dw_slice = mat2d_slice(dw, m, 0, 1, dw.cols);

        mat2d_sub(dw_slice, b, a);
        mat2d_num_mul(dw_slice, l);

        mat2d_free(b);
    }

    for (int n = 0; n < db.cols; n++)
    {
        MAT2D_POS(wiggled_bias, 0, n) += layer->wiggle_eipson;
    }

    Mat2D b = neuron_Y(layer->input, layer->weights, wiggled_bias);
    neuron_A(b, layer->active_func);
    neuron_LOSS(b, R);
    mat2d_sub(db, b, a);
    mat2d_num_mul(db, l);

    mat2d_sub(layer->weights, layer->weights, dw);
    mat2d_sub(layer->bias, layer->bias, db);

    mat2d_free(b);

    // back forward===================================================================================================
    for (int n = 0; n < bufed_input.cols; n++)
    {
        MAT2D_POS(bufed_input, 0, n) += layer->wiggle_eipson;
    }
    b = neuron_Y(bufed_input, bufed_weights, bufed_bias);
    neuron_LOSS(b, R);
    mat2d_sub(b, b, a);
    mat2d_num_division(b, layer->wiggle_eipson);

    Mat2D w_t = mat2d_t(layer->weights);
    // MAT_PRINT(w_t);
    // MAT_PRINT(b);

    Mat2D res = mat2d_alloc(b.rows, w_t.cols);
    // mat2d_dot(res, a, w_t);
    mat2d_dot(res, b, w_t);

    mat2d_free(b);
    mat2d_free(wiggled_bias);
    mat2d_free(wiggled_weight);
    mat2d_free(bufed_weights);
    mat2d_free(bufed_bias);
    mat2d_free(d);
    mat2d_free(w_t);
    mat2d_free(a);
    // mat2d_free(res);
    return res;
}

void neuron_learn_hidden_layer(NeuronLayer *layer, Mat2D loss)
{
    // float l = layer->learn_rate / layer->wiggle_eipson;

    for (int n = 0; n < loss.cols; n++)
    {
        MAT2D_POS(loss, 0, n) *= derivative(MAT2D_POS(layer->output, 0, n), layer->wiggle_eipson, layer->active_func);
    }

    Mat2D input_t = mat2d_t(layer->input);
    Mat2D dw = mat2d_alloc(input_t.rows, loss.cols);
    mat2d_dot(dw, input_t, loss);
    mat2d_num_mul(dw, layer->learn_rate);

    Mat2D db = loss;
    mat2d_num_mul(db, layer->learn_rate);

    mat2d_sub(layer->weights, layer->weights, dw);
    mat2d_sub(layer->bias, layer->bias, db);

    mat2d_free(input_t);
    mat2d_free(dw);
}

void neuron_forward(NeuronLayer *layer)
{
    mat2d_dot(layer->output, layer->input, layer->weights);
    mat2d_add(layer->output, layer->output, layer->bias);
    neuron_A(layer->output, layer->active_func);
}

void neuron_print_layer(NeuronLayer layer)
{
    printf("================================================================\n");
    MAT_PRINT(layer.input);
    MAT_PRINT(layer.weights);
    MAT_PRINT(layer.bias);
    MAT_PRINT(layer.output);
    printf("================================================================\n");
}
#endif // NN_COMPLATION

#endif // !NN_H
