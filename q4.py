"""
Question 4 Skeleton Code

Here you should implement and evaluate the Conditional Gaussian classifier.
NOTE: Do not modify or add any more import statements.
"""

import data
import numpy as np
import scipy.special  # might be useful!

# Import pyplot - plt.imshow is useful!
import matplotlib.pyplot as plt


def compute_mean_mles(train_data, train_labels):
    """
    Compute the mean estimate for each digit class

    Should return a numpy array of size (10,64)
    The ith row will correspond to the mean estimate for digit class i
    """
    means = np.zeros((10, 64))

    for i in range(0, 10):
        matrix_i_label = data.get_digits_by_label(train_data, train_labels, i)
        row_i = np.mean(matrix_i_label, axis=0)
        means[i] = row_i

    assert (means.shape == (10, 64))
    return means


def compute_sigma_mles(train_data, train_labels):
    """
    Compute the covariance estimate for each digit class

    Should return a three dimensional numpy array of shape (10, 64, 64)
    consisting of a covariance matrix for each digit class
    """
    covariances = np.zeros((10, 64, 64))
    means = compute_mean_mles(train_data, train_labels)

    for i in range(10):
        subset = data.get_digits_by_label(train_data, train_labels, i)
        difference = subset - means[i]  
        cov_matrix = np.dot(difference.T, difference) / difference.shape[0]
        covariances[i] = cov_matrix + 0.01 * np.eye(64)

    return covariances


def generative_likelihood(digits, means, covariances):
    """
    Compute the generative log-likelihood:
        log p(x|y,mu,Sigma)

    Should return an n x 10 numpy array
    """
    n = digits.shape[0]
    d = 64  
    result_transpose = np.zeros((10, n))

    for k in range(10):
        mu = means[k].reshape((d, 1)) 
        sigma = covariances[k]       
        det_sigma = np.linalg.det(sigma)
        inv_sigma = np.linalg.inv(sigma)

        for i in range(n):
            x_i = digits[i].reshape((d, 1))
            diff = x_i - mu
            mhl = np.dot(diff.T, np.dot(inv_sigma, diff))  
            log_prob = -0.5 * d * np.log(2 * np.pi) \
                       - 0.5 * np.log(det_sigma) \
                       - 0.5 * mhl.item()  

            result_transpose[k, i] = log_prob

    result = result_transpose.T 
    return result 



def conditional_likelihood(digits, means, covariances):
    """
    Compute the conditional likelihood:

        log p(y|x, mu, Sigma)

    This should be a numpy array of shape (n, 10)
    Where n is the number of datapoints and 10 corresponds to each digit class
    """
    n = digits.shape[0]
    gl_matrix = generative_likelihood(digits, means, covariances)
    log_prior = np.log(0.1)
    cond_likelihoods = np.zeros((n, 10))

    for i in range(n):
        log_px_given_y = gl_matrix[i]
        marginal = log_px_given_y[0] + log_prior
        for j in range(1, 10):
            marginal = np.logaddexp(marginal, log_px_given_y[j] + log_prior)

        for j in range(10):
            cond_likelihoods[i, j] = log_px_given_y[j] + log_prior - marginal

    return cond_likelihoods


def avg_conditional_likelihood(digits, labels, means, covariances):
    """
    Compute the average conditional likelihood over the true class labels

        AVG( log p(y_i|x_i, mu, Sigma) )

    i.e. the average log likelihood that the model assigns to the correct class label
    """
    cond_likelihoods = conditional_likelihood(digits, means, covariances)
    total_log_likelihood = 0
    n = digits.shape[0]

    for i in range(n):
        label = int(labels[i])
        total_log_likelihood += cond_likelihoods[i, label]

    return total_log_likelihood / n



def classify_data(digits, means, covariances):
    """
    Classify new points by taking the most likely posterior class
    """
    cond_likelihoods = conditional_likelihood(digits, means, covariances)
    n = digits.shape[0]
    results = np.zeros(n)

    for i in range(n):
        results[i] = np.argmax(cond_likelihoods[i])

    return results



def main():
    train_data, train_labels, test_data, test_labels = data.load_all_data("data")

    # Fit the model
    means = compute_mean_mles(train_data, train_labels)
    covariances = compute_sigma_mles(train_data, train_labels)

    # Evaluation: Parts (a) - (c)
     # Evaluate log-likelihoods
    avg_cond_train = avg_conditional_likelihood(train_data, train_labels,  means, covariances)
    avg_cond_test = avg_conditional_likelihood(test_data, test_labels,  means, covariances)

    print(f"TRAIN -  average conditional log-likelihood: {avg_cond_train}")
    print(f"TEST -  average conditional log-likelihood: {avg_cond_test}")

    # Classification performance
    train_preds = classify_data(train_data, means, covariances)
    test_preds = classify_data(test_data, means, covariances)

    train_accuracy = np.mean(train_preds == train_labels)
    test_accuracy = np.mean(test_preds == test_labels)

    print(f"Train Accuracy: {train_accuracy}")
    print(f"Test Accuracy: {test_accuracy}")

    ############### Diagonal Covariances ################

    # Create diagonal-only covariance matrices
    diagonal_only = []
    for c in range(10):
        full_cov = covariances[c]
        diag_cov = np.zeros_like(full_cov)
        np.fill_diagonal(diag_cov, np.diag(full_cov))
        diagonal_only.append(diag_cov)
    diag_covariances = np.stack(diagonal_only)

    # Evaluate diagonal covariances
    avg_cond_train_diag = avg_conditional_likelihood(train_data, train_labels, means, diag_covariances)
    avg_cond_test_diag = avg_conditional_likelihood(test_data, test_labels, means, diag_covariances)

    print(f"TRAIN -  average conditional log-likelihood for diagonal covariances: {avg_cond_train_diag}")
    print(f"TEST - average conditional log-likelihood for diagonal covariances: {avg_cond_test_diag}")

    # Classification with diagonal covariances
    train_preds_diag = classify_data(train_data, means, diag_covariances)
    test_preds_diag = classify_data(test_data, means, diag_covariances)

    train_accuracy_diag = np.mean(train_preds_diag == train_labels)
    test_accuracy_diag = np.mean(test_preds_diag == test_labels)

    print(f"Train Accuracy for diagonal: {train_accuracy_diag}")
    print(f"Test Accuracy for diagonal: {test_accuracy_diag}")


if __name__ == "__main__":
    main()
