import tensorflow as tf 
from tensorflow.keras import layers

# GAT Layer
class GATLayer(tf.keras.layers.Layer):
    def __init__(self, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim
    
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[0][-1], self.output_dim),
                                 initializer = 'glorot_uniform',
                                 trainable = True)
        self.a = self.add_weight(shape=(2 * self.output_dim, 1),
                                 initializer = 'glorot_uniform',
                                 trainable = True)
    def call (self, inputs):
        X, A = inputs
        h = tf.matmul(X, self.W)
        #tf.print("Shape of h:", tf.shape(h))
        #tf.print("Shape of attention vector:", tf.shape(self.a))

        #a_input = tf.concat([tf.repeat(h, repeats=N, axis=0), tf.tile(h, [N,1])], axis=1) # The problem is that we're creating a huge tensor before calculating the scores
        # Split attention vector into source and target components, resolve RAM memory problem 
        # calculate the attention coefficients without constructing a huge concatenation tensor
        a_left = self.a[:self.output_dim] # Select the first 128 elements of the attention vector.
        a_right =self.a[self.output_dim:] # Select the last 128 elements of the attention vector.

        # Compute source and target attention contributions separetely. 
        source = tf.matmul(h, a_left)
        target = tf.matmul(h, a_right)

        # Apply broadcasting
        e = tf.nn.leaky_relu(source + tf.transpose(target))
        #tf.print("Shape of attention scores:", tf.shape(e))
        #tf.debugging.assert_equal(tf.shape(e), tf.shape(A), message="Attention scores and adjacency matrix must have the same shape")

        # Mask non-connected node 
        zero_vec = -9e15 * tf.ones_like(e)
        attention = tf.where(A > 0, e, zero_vec)
        attention = tf.nn.softmax(attention, axis=1)
        h_prime = tf.matmul(attention, h)
        return tf.nn.elu(h_prime)