# %% Experiment A
import os 
import numpy as np
import tensorflow as tf
import networkx as nx
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from collections import Counter
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from Grafo_sinerror_copy import multicancer_graph2

# Project directories (input data and generated files remain local)
Project_dir = Path(__file__).resolve().parent
data_dir = Project_dir / "data"
splits_dir = data_dir / "splits"
models_dir = Project_dir / "models"
results_dir = Project_dir / "results"
for directory in (splits_dir, models_dir, results_dir):
    directory.mkdir(parents=True, exist_ok=True)

# Directory to save iGAT results
save_dir = str(results_dir / "iGAT_Experiment_A")
os.makedirs(save_dir, exist_ok=True)

# Import the layers from indedendent scrip
from GAT_layers import GATLayer

# Fixed vocabulary of node types (ensures constant features dimention)
classification_types = ["cancer", "gen", "metabolite", "microbiota", "miRNA"]
molecular_types = ["gen", "metabolite", "microbiota", "miRNA"]

def train_model():
    # Load graph 
    G = multicancer_graph2()
    nodes = sorted(G.nodes(), key=lambda x: x[0].lower())
    print("Num of nodes:", G.number_of_nodes())
    print("Num of edges:", G.number_of_edges())

    # One-hot encode the types of nodes (one-hot on molecular_types)
    node_types = [G.nodes[n]['tipo'] for n in nodes]
    type_to_idx= {t: i for i, t in enumerate(classification_types)}
    type_indices =[type_to_idx.get(t, type_to_idx["cancer"]) for t in node_types]
    X = tf.one_hot(type_indices, depth=len(classification_types), dtype=tf.float32)

    # Define the types of cancer you want to classify
    cancer_map = {"Melanoma": 0, "SCC": 1, "BCC": 2}

    # Assing labels to all nodes based on cancer connection 
    node_labels = []
    for n in nodes:
        if n in cancer_map:
            label = cancer_map[n]
        else:
            cancer_neighbors = [nbr for nbr in G.neighbors(n) if nbr in cancer_map]
            if cancer_neighbors:
                most_common = Counter(cancer_neighbors).most_common(1)[0][0]
                label = cancer_map[most_common]
            else:
                label = -1
        node_labels.append(label)

    # Filter labeled nodes 
    labeled_indices = [i for i, n in enumerate(nodes) if G.nodes[n]["tipo"] in molecular_types and node_labels[i] != -1]
    if len(labeled_indices) == 0:
        raise ValueError("There are no labeled nodes. Verify that ‘Melanoma’, ‘SCC’, ‘BCC’n exist in the graph")
    print("Molecular factors selected:", len(labeled_indices))

    # Train/test split
    # Load the same data split used in GCN
    split = np.load(splits_dir / "GCN_Experiment_A_split.npz")
    train_nodes = split["train_nodes"]
    val_nodes = split["val_nodes"]
    test_nodes = split["test_nodes"]

    # Map node names to their indices in the iGAT graph
    node_to_idx = {node: i for i, node in enumerate (nodes)}
    train_idx = [node_to_idx[n] for n in train_nodes]
    val_idx = [node_to_idx[n] for n in val_nodes]
    test_idx = [node_to_idx[n] for n in test_nodes]

    # Prepare the labels
    y_train = tf.constant([node_labels[i] for i in train_idx], dtype=tf.int32)
    y_val = tf.constant([node_labels[i] for i in val_idx], dtype=tf.int32)
    y_test = tf.constant([node_labels[i] for i in test_idx], dtype=tf.int32)

    print("\n==== iGAT Data Split ====")
    print({"Training": len(train_idx), "Validation": len(val_idx), "Testing": len(test_idx)})
    print("Total:", len(train_idx) + len(val_idx) + len(test_idx))
    print("Molecular factors:", len(labeled_indices))

    # The assertions verify that no molecular factor appears in more than one subset
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    # Matrix of adjacency
    A = nx.to_numpy_array(G, nodelist=nodes) # Experiment A --> We retain all connections, including those for validation and test factors related to melanoma, SCC, and BCC.
    np.fill_diagonal(A, 1) # add self-loops allow each node to include its own information when calculating the attention weight.
    A = tf.convert_to_tensor(A, dtype=tf.float32)

    # Build model GAT 
    num_classes = len(cancer_map)
    X_input = tf.keras.Input(shape=(len(classification_types),), name='X_input')
    A_input = tf.keras.Input(shape=(None,), name='A_input')

    H1 = GATLayer(128)([X_input, A_input])
    H1 = tf.keras.layers.Dropout(0.5)(H1)
    H2 = GATLayer(64)([H1, A_input])
    H3 = tf.keras.layers.Dense(num_classes, activation="softmax")(H2)

    model = tf.keras.Model(inputs=[X_input, A_input], outputs=H3)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

    # Manual training loop
    epochs = 500

    # Initialize list for losses 
    train_losses = []
    val_losses = []

    # Early stopping configuration 
    patience = 30 # allow 30 consecutive epochs without sufficient improvement
    min_delta = 0.001 # require validation loss to improve by at least 0.001 to reset patience
    best_val_loss = float("inf")
    best_weights = None # Store the model parameters corresponding to the best validation performance. 
    best_epoch = 0
    wait = 0 

    for epoch in range(epochs):
        with tf.GradientTape() as tape:
            logits = model([X, A], training=True)
            logits_train = tf.gather(logits, train_idx)
            loss = tf.keras.losses.sparse_categorical_crossentropy(y_train, logits_train)
            loss = tf.reduce_mean(loss)
        
        grads = tape.gradient(loss, model.trainable_variables)
        model.optimizer.apply_gradients(zip(grads, model.trainable_variables))

        # Validation 
        logits_val = model([X, A], training=False) # We want to evaluate the model without applying Dropout
        logits_val = tf.gather(logits_val, val_idx)
        val_loss = tf.keras.losses.sparse_categorical_crossentropy(y_val, logits_val)
        val_loss = tf.reduce_mean(val_loss)

        train_losses.append(float(loss.numpy()))
        val_losses.append(float(val_loss.numpy()))

        # Early stopping
        current_val_loss = float(val_loss.numpy())
        if current_val_loss < best_val_loss - min_delta:
            best_val_loss = current_val_loss
            best_epoch = epoch + 1
            best_weights = model.get_weights()
            wait = 0
        else:
            wait += 1

        # Print training progress
        if epoch % 50 == 0:
            print(f"Epoch {epoch + 1}: "
                  f"Train Loss = {loss.numpy():.4f}, "
                  f"Validation Loss = {val_loss.numpy():.4f}")

        # Stop if validation loss hasn't improved    
        if wait >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

    if best_weights is not None:
        model.set_weights(best_weights)
        # Verify respored model performance
        restored_predict = model([X, A], training=False)
        restored_val_predict = tf.gather(restored_predict, val_idx)
        restored_val_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_val, restored_val_predict))
        print("Predictions shape:", restored_val_predict.shape)
        print("Validation loss shape:", restored_val_loss.shape)    
        print(f"Restored validation loss: "
              f"{float(restored_val_loss.numpy()):.4f}")
        assert np.isclose(restored_val_loss.numpy(), best_val_loss, atol=1e-5), "Restored weights do not match the saved validation loss"

    print("\n==== Early Stopping Results ====")
    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Total epochs trained:", len(train_losses))

    # Learning curves
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training loss")
    plt.plot(val_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("iGAT Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, "iGAT_A_Learning_Curves.png"), dpi=150)
    plt.close()

    print("\n==== Learning History iGAT ====")
    print("Training loss values:", len(train_losses))
    print("Validation loss values:", len(val_losses))
    assert len(train_losses) == len(val_losses)
    assert len(train_losses) <= epochs

    # Evaluation of test set
    logits = model([X, A], training=False)
    pred_all = tf.argmax(logits, axis=-1).numpy()
    pred_test = pred_all[test_idx]
    y_test_np = y_test.numpy()

    print("\n==== iGAT Experiment A: Test Evaluation")
    print("Test factoors:", len(test_idx))
    print("Predictions:", len(pred_test))
    print("True labels:", len(y_test_np))

    assert len(pred_test) == len(y_test_np) == 272

    # Accuracy on labeled nodes 
    test_accuracy = np.mean(pred_test == y_test_np)
    print("\n==== Expiment A: Test Result ====")
    print(f"\nTest accuracy {float(test_accuracy):.2f}")

    # Report for each cancer type
    print("\n Classification report (test only):")
    print(classification_report(y_test_np, pred_test, target_names=["Melanoma", "SCC", "BCC"], zero_division=0))

    # ROC curves (train, validation and test)
    classes = ["Melanoma", "SCC", "BCC"]
    n_classes = len(classes)

    # Probabilities of the model
    proba = logits.numpy() # shape (N_nodes, 3)

    #Extrac probabilities of train validation and test
    train_proba = proba[train_idx]
    val_proba = proba[val_idx]
    test_proba = proba[test_idx]

    # Real labels
    y_train_np = np.array([node_labels[i]for i in train_idx])
    y_val_np = np.array([node_labels[i] for i in val_idx])
    y_test_np = np.array([node_labels[i]for i in test_idx])

    # Binarize labels for one-vs-rest ROC
    y_train_bin = label_binarize(y_train_np, classes=[0,1,2])
    y_val_bin = label_binarize(y_val_np, classes=[0,1,2])
    y_test_bin = label_binarize(y_test_np, classes=[0,1,2])

    def plot_multiclass_roc(y_true_bin, y_proba, title, filename):
        plt.figure(figsize=(8,6))
        for i in range(n_classes):
            fpr, tpr, _ =roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.3f})")
        plt.plot([0,1], [0,1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(title)
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(save_dir, filename), dpi=150)
        plt.close()

    # Train ROC
    plot_multiclass_roc(y_train_bin, train_proba, "ROC - Training", "ROC_Training.png")
    # Validation ROC
    plot_multiclass_roc(y_val_bin, val_proba, "ROC - Validation", "ROC_Validation.png")
    # Test ROC
    plot_multiclass_roc(y_test_bin, test_proba, "ROC - Test", "ROC_Test.png")

    # Confusion matrix
    cm = confusion_matrix(y_test_np, pred_test, labels=[0, 1, 2])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Melanoma", "SCC", "BCC"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Test Confusion Matrix - iGAT Experiment A")
    plt.savefig(os.path.join(save_dir, "iGAT_cm_experimentA.png"), dpi=150)
    plt.close()

    print("✔ Script finalizado correctamente")

    # Save model GCN 
    model.save(models_dir / "iGAT_Experiment_A_train.keras")
    print("iGAT model successfully saved to 'iGAT_Experiment_A_train.keras'")
    np.savez(splits_dir / "GCN_Experiment_A_split.npz",
             train_nodes=np.array([nodes[i] for i in train_idx]),
             val_nodes=np.array([nodes[i] for i in val_idx]),
             test_nodes=np.array([nodes[i] for i in test_idx]))
    print("Experiment A model and split saved.") 

if __name__ == "__main__":
    train_model()

# %% Experiment A --> MODEL STABILITY
import os 
import numpy as np
import tensorflow as tf
import networkx as nx
import pandas as pd 
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, roc_auc_score, balanced_accuracy_score, f1_score)
from collections import Counter
from sklearn.preprocessing import label_binarize
from Grafo_sinerror_copy import multicancer_graph2

# Directory to save iGAT results
save_dir = str(results_dir / "Experiment_A" / "Model_Stability_10_rept")
os.makedirs(save_dir, exist_ok=True)

# Import the layers from indedendent scrip
from GAT_layers import GATLayer

# Fixed vocabulary of node types (ensures constant features dimention)
classification_types = ["cancer", "gen", "metabolite", "microbiota", "miRNA"]
molecular_types = ["gen", "metabolite", "microbiota", "miRNA"]

def train_model():
    # Load graph 
    G = multicancer_graph2()
    nodes = sorted(G.nodes(), key=lambda x: x[0].lower())
    print("Num of nodes:", G.number_of_nodes())
    print("Num of edges:", G.number_of_edges())

    # One-hot encode the types of nodes (one-hot on molecular_types)
    node_types = [G.nodes[n]['tipo'] for n in nodes]
    type_to_idx= {t: i for i, t in enumerate(classification_types)}
    type_indices =[type_to_idx.get(t, type_to_idx["cancer"]) for t in node_types]
    X = tf.one_hot(type_indices, depth=len(classification_types), dtype=tf.float32)

    # Define the types of cancer you want to classify
    cancer_map = {"Melanoma": 0, "SCC": 1, "BCC": 2}

    # Assing labels to all nodes based on cancer connection 
    node_labels = []
    for n in nodes:
        if n in cancer_map:
            label = cancer_map[n]
        else:
            cancer_neighbors = [nbr for nbr in G.neighbors(n) if nbr in cancer_map]
            if cancer_neighbors:
                most_common = Counter(cancer_neighbors).most_common(1)[0][0]
                label = cancer_map[most_common]
            else:
                label = -1
        node_labels.append(label)

    # Filter labeled nodes 
    labeled_indices = [i for i, n in enumerate(nodes) if G.nodes[n]["tipo"] in molecular_types and node_labels[i] != -1]
    if len(labeled_indices) == 0:
        raise ValueError("There are no labeled nodes. Verify that ‘Melanoma’, ‘SCC’, ‘BCC’n exist in the graph")
    print("Molecular factors selected:", len(labeled_indices))

    # Train/test split
    # Load the same data split used in GCN
    split = np.load(splits_dir / "GCN_Experiment_A_split.npz")
    train_nodes = split["train_nodes"]
    val_nodes = split["val_nodes"]
    test_nodes = split["test_nodes"]

    # Map node names to their indices in the iGAT graph
    node_to_idx = {node: i for i, node in enumerate (nodes)}
    train_idx = [node_to_idx[n] for n in train_nodes]
    val_idx = [node_to_idx[n] for n in val_nodes]
    test_idx = [node_to_idx[n] for n in test_nodes]

    # Prepare the labels
    y_train = tf.constant([node_labels[i] for i in train_idx], dtype=tf.int32)
    y_val = tf.constant([node_labels[i] for i in val_idx], dtype=tf.int32)
    y_test = tf.constant([node_labels[i] for i in test_idx], dtype=tf.int32)

    print("\n==== iGAT Data Split ====")
    print({"Training": len(train_idx), "Validation": len(val_idx), "Testing": len(test_idx)})
    print("Total:", len(train_idx) + len(val_idx) + len(test_idx))
    print("Molecular factors:", len(labeled_indices))

    # The assertions verify that no molecular factor appears in more than one subset
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    # Matrix of adjacency
    A = nx.to_numpy_array(G, nodelist=nodes) # Experiment A --> We retain all connections, including those for validation and test factors related to melanoma, SCC, and BCC.
    np.fill_diagonal(A, 1) # add self-loops allow each node to include its own information when calculating the attention weight.
    A = tf.convert_to_tensor(A, dtype=tf.float32)

    # Model Stability
    seeds = list(range(40, 50))
    model_stability = []
    # Store results 
    all_cm = [] # cunfusion matrices
    all_train_losses = [] # learning history
    all_val_losses = [] # learning history
    all_test_prob = [] # test probabilities 
    all_test_labels = [] # test labels

    # Directory for model stability results
    stability_dir = os.path.join(save_dir, "Model_Stability_Experiment_A")
    os.makedirs(stability_dir, exist_ok=True)
    
    for seed in seeds:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        print(f"\n==== Model Stability: Seed {seed} ====")

        # Build model GAT 
        num_classes = len(cancer_map)
        X_input = tf.keras.Input(shape=(len(classification_types),), name='X_input')
        A_input = tf.keras.Input(shape=(None,), name='A_input')

        H1 = GATLayer(128)([X_input, A_input])
        H1 = tf.keras.layers.Dropout(0.5)(H1)
        H2 = GATLayer(64)([H1, A_input])
        H3 = tf.keras.layers.Dense(num_classes, activation="softmax")(H2)

        model = tf.keras.Model(inputs=[X_input, A_input], outputs=H3)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

        # Manual training loop
        epochs = 500

        # Initialize list for losses 
        train_losses = []
        val_losses = []

        # Early stopping configuration 
        patience = 30 # allow 30 consecutive epochs without sufficient improvement
        min_delta = 0.001 # require validation loss to improve by at least 0.001 to reset patience
        best_val_loss = float("inf")
        best_weights = None # Store the model parameters corresponding to the best validation performance. 
        best_epoch = 0
        wait = 0 

        for epoch in range(epochs):
            with tf.GradientTape() as tape:
                logits = model([X, A], training=True)
                logits_train = tf.gather(logits, train_idx)
                loss = tf.keras.losses.sparse_categorical_crossentropy(y_train, logits_train)
                loss = tf.reduce_mean(loss)
            
            grads = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(grads, model.trainable_variables))

            # Validation 
            logits_val = model([X, A], training=False) # We want to evaluate the model without applying Dropout
            logits_val = tf.gather(logits_val, val_idx)
            val_loss = tf.keras.losses.sparse_categorical_crossentropy(y_val, logits_val)
            val_loss = tf.reduce_mean(val_loss)

            train_losses.append(float(loss.numpy()))
            val_losses.append(float(val_loss.numpy()))

            # Early stopping
            current_val_loss = float(val_loss.numpy())
            if current_val_loss < best_val_loss - min_delta:
                best_val_loss = current_val_loss
                best_epoch = epoch + 1
                best_weights = model.get_weights()
                wait = 0
            else:
                wait += 1

            # Print training progress
            if epoch % 50 == 0:
                print(f"Epoch {epoch + 1}: "
                    f"Train Loss = {loss.numpy():.4f}, "
                    f"Validation Loss = {val_loss.numpy():.4f}")

            # Stop if validation loss hasn't improved    
            if wait >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        if best_weights is not None:
            model.set_weights(best_weights)
            # Verify respored model performance
            restored_predict = model([X, A], training=False)
            restored_val_predict = tf.gather(restored_predict, val_idx)
            restored_val_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_val, restored_val_predict))
            print("Predictions shape:", restored_val_predict.shape)
            print("Validation loss shape:", restored_val_loss.shape)    
            print(f"Restored validation loss: "
                f"{float(restored_val_loss.numpy()):.4f}")
            assert np.isclose(restored_val_loss.numpy(), best_val_loss, atol=1e-5), "Restored weights do not match the saved validation loss"

        print("\n==== Early Stopping Results ====")
        print("Best epoch:", best_epoch)
        print(f"Best validation loss: {best_val_loss:.4f}")
        print("Total epochs trained:", len(train_losses))

        # Learning curves
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training loss")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-entropy loss")
        plt.title("iGAT Training and Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(stability_dir, f"iGAT_A_seed_{seed}_Learning_Curves.png"), dpi=150)
        plt.close()

        print("\n==== Learning History iGAT ====")
        print("Training loss values:", len(train_losses))
        print("Validation loss values:", len(val_losses))
        assert len(train_losses) == len(val_losses)
        assert len(train_losses) <= epochs

        # Evaluation of test set
        logits = model([X, A], training=False)
        pred_all = tf.argmax(logits, axis=-1).numpy()
        pred_test = pred_all[test_idx]
        y_test_np = y_test.numpy()

        print("\n==== iGAT Experiment A: Test Evaluation")
        print("Test factors:", len(test_idx))
        print("Predictions:", len(pred_test))
        print("True labels:", len(y_test_np))

        assert len(pred_test) == len(y_test_np) == 272

        # Accuracy on labeled nodes 
        test_accuracy = np.mean(pred_test == y_test_np)
        balanced_accuracy = balanced_accuracy_score(y_test_np, pred_test)
        macro_f1 = f1_score(y_test_np, pred_test, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test_np, pred_test, average="weighted", zero_division=0)

        print("\n==== Expiment A: Test Result ====")
        print(f"Tets Accuracy: {test_accuracy:.4f}")
        print(f"Balanced Accusracy: {balanced_accuracy:.4f}")
        print(f"Macro F1-score: {macro_f1:.4f}")
        print(f"Weighted F1-score: {weighted_f1:.4f}")

        # Report for each cancer type
        print("\n Classification report (test only):")
        print(classification_report(y_test_np, pred_test, labels=[0, 1, 2], target_names=["Melanoma", "SCC", "BCC"], zero_division=0))

        # ROC curves (train, validation and test)
        classes = ["Melanoma", "SCC", "BCC"]
        n_classes = len(classes)

        # Probabilities of the model
        proba = logits.numpy() # shape (N_nodes, 3)

        #Extrac probabilities of train validation and test
        train_proba = proba[train_idx]
        val_proba = proba[val_idx]
        test_proba = proba[test_idx]

        # Real labels
        y_train_np = np.array([node_labels[i]for i in train_idx])
        y_val_np = np.array([node_labels[i] for i in val_idx])
        y_test_np = np.array([node_labels[i]for i in test_idx])

        # Binarize labels for one-vs-rest ROC
        y_train_bin = label_binarize(y_train_np, classes=[0,1,2])
        y_val_bin = label_binarize(y_val_np, classes=[0,1,2])
        y_test_bin = label_binarize(y_test_np, classes=[0,1,2])

        # Calculate test AUC for each cancer subtype
        auc_melanoma = roc_auc_score(y_test_bin[:, 0], test_proba[:, 0])
        auc_SCC = roc_auc_score(y_test_bin[:, 1], test_proba[:, 1])
        auc_BCC = roc_auc_score(y_test_bin[:, 2], test_proba[:, 2])
        # Macro-average AUC
        macro_auc = np.mean([auc_melanoma, auc_SCC, auc_BCC])

        def plot_multiclass_roc(y_true_bin, y_proba, title, filename):
            plt.figure(figsize=(8,6))
            for i in range(n_classes):
                fpr, tpr, _ =roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.3f})")
            plt.plot([0,1], [0,1], "k--", lw=1)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(title)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(stability_dir, filename), dpi=150)
            plt.close()

        # Train ROC
        plot_multiclass_roc(y_train_bin, train_proba, "ROC - Training", f"iGAT_A_seed_{seed}_ROC_Training.png")
        # Validation ROC
        plot_multiclass_roc(y_val_bin, val_proba, "ROC - Validation", f"iGAT_A_seed_{seed}_ROC_Validation.png")
        # Test ROC
        plot_multiclass_roc(y_test_bin, test_proba, "ROC - Test", f"iGAT_A_seed_{seed}_ROC_Test.png")

        # Confusion matrix
        cm = confusion_matrix(y_test_np, pred_test, labels=[0, 1, 2])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Melanoma", "SCC", "BCC"])
        disp.plot(cmap="Blues", values_format="d")
        plt.title("Test Confusion Matrix - iGAT Experiment A")
        plt.savefig(os.path.join(stability_dir, f"iGAT_A_seed_{seed}_Confusion_Matrix.png"), dpi=150) 
        plt.close()

        # Store performance metrics
        model_stability.append({"Seed": seed,
                               "Test Accuracy": test_accuracy,
                               "Balanced Accuracy": balanced_accuracy,
                               "Macro F1-score": macro_f1,
                                "Weighted F1-score": weighted_f1,
                                "AUC Melanoma": auc_melanoma,
                                "AUC SCC": auc_SCC,
                                "AUC BCC": auc_BCC,
                                "Macro AUC": macro_auc,
                                "Best Validation Loss": best_val_loss,
                                "Best Epoch": best_epoch,
                                "Total Epochs": len(train_losses)})
        all_cm.append(cm.copy())
        all_train_losses.append(train_losses.copy())
        all_val_losses.append(val_losses.copy())
        all_test_prob.append(test_proba.copy())
        all_test_labels.append(y_test_np.copy())

        # Export performance metrics
        df_stability = pd.DataFrame(model_stability)

        df_stability.to_csv(os.path.join(stability_dir, "iGAT_A_Model_Stability.csv"), index=False)

        # Save numerical results for each seed
        np.savez_compressed(os.path.join(stability_dir, f"iGAT_A_seed_{seed}_Results.npz"),
                            seed=seed,
                            confusion_matrix=cm,
                            train_losses=np.array(train_losses),
                            val_losses=np.array(val_losses),
                            train_probs=train_proba,
                            train_labels=y_train_np,
                            val_probs=val_proba,
                            val_labels=y_val_np,
                            test_probs=test_proba,
                            test_labels=y_test_np,
                            best_epoch=best_epoch)

        print(f"Experiment A model stability: Seed {seed} results saved.")

    # Statistical summary of model stability
    df_stability = pd.DataFrame(model_stability)

    summary_stability = df_stability.drop(columns=["Seed"]).agg(["mean", "std", "min", "max"]).T

    print("\n==== iGAT Experiment A: Model Stability ====")
    print(summary_stability.round(4))

    summary_stability.to_csv(os.path.join(stability_dir, "iGAT_A_Model_Stability_Summary.csv"))

if __name__ == "__main__":
    train_model()

#%% Experiment A --> DATASET STABILITY 
import os 
import numpy as np
import tensorflow as tf
import networkx as nx
import pandas as pd 
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, roc_auc_score, balanced_accuracy_score, f1_score)
from collections import Counter
from sklearn.preprocessing import label_binarize
from Grafo_sinerror_copy import multicancer_graph2

# Directory to save iGAT results
save_dir = str(results_dir / "Experiment_A" / "Dataset_Stability_10_rept")
os.makedirs(save_dir, exist_ok=True)

# Import the layers from indedendent scrip
from GAT_layers import GATLayer

# Fixed vocabulary of node types (ensures constant features dimention)
classification_types = ["cancer", "gen", "metabolite", "microbiota", "miRNA"]
molecular_types = ["gen", "metabolite", "microbiota", "miRNA"]

def train_model():
    # Load graph 
    G = multicancer_graph2()
    nodes = sorted(G.nodes(), key=lambda x: x[0].lower())
    print("Num of nodes:", G.number_of_nodes())
    print("Num of edges:", G.number_of_edges())

    # One-hot encode the types of nodes (one-hot on molecular_types)
    node_types = [G.nodes[n]['tipo'] for n in nodes]
    type_to_idx= {t: i for i, t in enumerate(classification_types)}
    type_indices =[type_to_idx.get(t, type_to_idx["cancer"]) for t in node_types]
    X = tf.one_hot(type_indices, depth=len(classification_types), dtype=tf.float32)

    # Define the types of cancer you want to classify
    cancer_map = {"Melanoma": 0, "SCC": 1, "BCC": 2}

    # Assing labels to all nodes based on cancer connection 
    node_labels = []
    for n in nodes:
        if n in cancer_map:
            label = cancer_map[n]
        else:
            cancer_neighbors = [nbr for nbr in G.neighbors(n) if nbr in cancer_map]
            if cancer_neighbors:
                most_common = Counter(cancer_neighbors).most_common(1)[0][0]
                label = cancer_map[most_common]
            else:
                label = -1
        node_labels.append(label)

    # Filter labeled nodes 
    labeled_indices = [i for i, n in enumerate(nodes) if G.nodes[n]["tipo"] in molecular_types and node_labels[i] != -1]
    if len(labeled_indices) == 0:
        raise ValueError("There are no labeled nodes. Verify that ‘Melanoma’, ‘SCC’, ‘BCC’n exist in the graph")
    print("Molecular factors selected:", len(labeled_indices))

    # Matrix of adjacency
    A = nx.to_numpy_array(G, nodelist=nodes) # Experiment A --> We retain all connections, including those for validation and test factors related to melanoma, SCC, and BCC.
    np.fill_diagonal(A, 1) # add self-loops allow each node to include its own information when calculating the attention weight.
    A = tf.convert_to_tensor(A, dtype=tf.float32)

    # Dataset Stability
    split_seeds = list(range(40, 50))
    training_seed = 42
    dataset_stability = []
    # Store results 
    all_cm = [] # cunfusion matrices
    all_train_losses = [] # learning history
    all_val_losses = [] # learning history
    all_test_prob = [] # test probabilities 
    all_test_labels = [] # test labels

    # Directory for dataset stability results
    stability_dir = os.path.join(save_dir, "Dataset_Stability_Experiment_A")
    os.makedirs(stability_dir, exist_ok=True)

    # Shared dataset partitions generated before by GCN_A dataset stability
    split_dir = splits_dir

    # Map node names to their indices in the iGAT graph
    node_to_idx = {node: i for i, node in enumerate (nodes)}

    for split_seed in split_seeds:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(training_seed)
        print(f"\n==== Dataset Stability: Split Seed {split_seed} ====")
        print(f"Training Seed: {training_seed}")

        # Load the same dataset partitions use before in GCN_A
        split = np.load(os.path.join(split_dir, f"Dataset_Split_Seed_{split_seed}.npz"), allow_pickle=True)

        # Prepare labels 
        train_nodes = split["train_nodes"]
        val_nodes = split["val_nodes"]
        test_nodes = split["test_nodes"]

        train_idx = [node_to_idx[n] for n in train_nodes]
        val_idx = [node_to_idx[n] for n in val_nodes]
        test_idx = [node_to_idx[n] for n in test_nodes]

        y_train = tf.constant([node_labels[i] for i in train_idx], dtype=tf.int32)
        y_val = tf.constant([node_labels[i] for i in val_idx], dtype=tf.int32)
        y_test = tf.constant([node_labels[i] for i in test_idx], dtype=tf.int32)

        # Dataset partition verification
        # The assertions verify that no molecular factor appears in more than one subset
        assert len(set(train_idx) & set(val_idx)) == 0
        assert len(set(train_idx) & set(test_idx)) == 0
        assert len(set(val_idx) & set(test_idx)) == 0
        assert (set(train_idx) | set(val_idx) | set(test_idx)) == set(labeled_indices)

        print("\n==== Data Split ====")
        print({"Training:": len(train_idx), "Validation:": len(val_idx), "Testing:": len(test_idx)})
        print("Total:", len(train_idx) + len(val_idx) + len(test_idx))
        print("Molecular factors:", len(labeled_indices))
        print("Dataset partitions successfully verified")

        # Build model GAT 
        num_classes = len(cancer_map)
        X_input = tf.keras.Input(shape=(len(classification_types),), name='X_input')
        A_input = tf.keras.Input(shape=(None,), name='A_input')

        H1 = GATLayer(128)([X_input, A_input])
        H1 = tf.keras.layers.Dropout(0.5)(H1)
        H2 = GATLayer(64)([H1, A_input])
        H3 = tf.keras.layers.Dense(num_classes, activation="softmax")(H2)

        model = tf.keras.Model(inputs=[X_input, A_input], outputs=H3)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

        # Manual training loop
        epochs = 500

        # Initialize list for losses 
        train_losses = []
        val_losses = []

        # Early stopping configuration 
        patience = 30 # allow 30 consecutive epochs without sufficient improvement
        min_delta = 0.001 # require validation loss to improve by at least 0.001 to reset patience
        best_val_loss = float("inf")
        best_weights = None # Store the model parameters corresponding to the best validation performance. 
        best_epoch = 0
        wait = 0 

        for epoch in range(epochs):
            with tf.GradientTape() as tape:
                logits = model([X, A], training=True)
                logits_train = tf.gather(logits, train_idx)
                loss = tf.keras.losses.sparse_categorical_crossentropy(y_train, logits_train)
                loss = tf.reduce_mean(loss)
            
            grads = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(grads, model.trainable_variables))

            # Validation 
            logits_val = model([X, A], training=False) # We want to evaluate the model without applying Dropout
            logits_val = tf.gather(logits_val, val_idx)
            val_loss = tf.keras.losses.sparse_categorical_crossentropy(y_val, logits_val)
            val_loss = tf.reduce_mean(val_loss)

            train_losses.append(float(loss.numpy()))
            val_losses.append(float(val_loss.numpy()))

            # Early stopping
            current_val_loss = float(val_loss.numpy())
            if current_val_loss < best_val_loss - min_delta:
                best_val_loss = current_val_loss
                best_epoch = epoch + 1
                best_weights = model.get_weights()
                wait = 0
            else:
                wait += 1

            # Print training progress
            if epoch % 50 == 0:
                print(f"Epoch {epoch + 1}: "
                    f"Train Loss = {loss.numpy():.4f}, "
                    f"Validation Loss = {val_loss.numpy():.4f}")

            # Stop if validation loss hasn't improved    
            if wait >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        if best_weights is not None:
            model.set_weights(best_weights)
            # Verify respored model performance
            restored_predict = model([X, A], training=False)
            restored_val_predict = tf.gather(restored_predict, val_idx)
            restored_val_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_val, restored_val_predict))
            print("Predictions shape:", restored_val_predict.shape)
            print("Validation loss shape:", restored_val_loss.shape)    
            print(f"Restored validation loss: "
                f"{float(restored_val_loss.numpy()):.4f}")
            assert np.isclose(restored_val_loss.numpy(), best_val_loss, atol=1e-5), "Restored weights do not match the saved validation loss"

        print("\n==== Early Stopping Results ====")
        print("Best epoch:", best_epoch)
        print(f"Best validation loss: {best_val_loss:.4f}")
        print("Total epochs trained:", len(train_losses))

        # Learning curves
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training loss")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-entropy loss")
        plt.title("iGAT Training and Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(stability_dir, f"iGAT_A_split_{split_seed}_Learning_Curves.png"), dpi=150)
        plt.close()

        print("\n==== Learning History iGAT ====")
        print("Training loss values:", len(train_losses))
        print("Validation loss values:", len(val_losses))
        assert len(train_losses) == len(val_losses)
        assert len(train_losses) <= epochs

        # Evaluation of test set
        logits = model([X, A], training=False)
        pred_all = tf.argmax(logits, axis=-1).numpy()
        pred_test = pred_all[test_idx]
        y_test_np = y_test.numpy()

        print("\n==== iGAT Experiment A: Test Evaluation")
        print("Test factors:", len(test_idx))
        print("Predictions:", len(pred_test))
        print("True labels:", len(y_test_np))

        assert len(pred_test) == len(y_test_np) == 272

        # Accuracy on labeled nodes 
        test_accuracy = np.mean(pred_test == y_test_np)
        balanced_accuracy = balanced_accuracy_score(y_test_np, pred_test)
        macro_f1 = f1_score(y_test_np, pred_test, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test_np, pred_test, average="weighted", zero_division=0)

        print("\n==== Expiment A: Test Result ====")
        print(f"Tets Accuracy: {test_accuracy:.4f}")
        print(f"Balanced Accusracy: {balanced_accuracy:.4f}")
        print(f"Macro F1-score: {macro_f1:.4f}")
        print(f"Weighted F1-score: {weighted_f1:.4f}")

        # Report for each cancer type
        print("\n Classification report (test only):")
        print(classification_report(y_test_np, pred_test, labels=[0, 1, 2], target_names=["Melanoma", "SCC", "BCC"], zero_division=0))

        # ROC curves (train, validation and test)
        classes = ["Melanoma", "SCC", "BCC"]
        n_classes = len(classes)

        # Probabilities of the model
        proba = logits.numpy() # shape (N_nodes, 3)

        #Extrac probabilities of train validation and test
        train_proba = proba[train_idx]
        val_proba = proba[val_idx]
        test_proba = proba[test_idx]

        # Real labels
        y_train_np = np.array([node_labels[i]for i in train_idx])
        y_val_np = np.array([node_labels[i] for i in val_idx])
        y_test_np = np.array([node_labels[i]for i in test_idx])

        # Binarize labels for one-vs-rest ROC
        y_train_bin = label_binarize(y_train_np, classes=[0,1,2])
        y_val_bin = label_binarize(y_val_np, classes=[0,1,2])
        y_test_bin = label_binarize(y_test_np, classes=[0,1,2])

        # Calculate test AUC for each cancer subtype
        auc_melanoma = roc_auc_score(y_test_bin[:, 0], test_proba[:, 0])
        auc_SCC = roc_auc_score(y_test_bin[:, 1], test_proba[:, 1])
        auc_BCC = roc_auc_score(y_test_bin[:, 2], test_proba[:, 2])
        # Macro-average AUC
        macro_auc = np.mean([auc_melanoma, auc_SCC, auc_BCC])

        def plot_multiclass_roc(y_true_bin, y_proba, title, filename):
            plt.figure(figsize=(8,6))
            for i in range(n_classes):
                fpr, tpr, _ =roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.3f})")
            plt.plot([0,1], [0,1], "k--", lw=1)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(title)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(stability_dir, filename), dpi=150)
            plt.close()

        # Train ROC
        plot_multiclass_roc(y_train_bin, train_proba, "ROC - Training", f"iGAT_A_split_{split_seed}_ROC_Training.png")
        # Validation ROC
        plot_multiclass_roc(y_val_bin, val_proba, "ROC - Validation", f"iGAT_A_split_{split_seed}_ROC_Validation.png")
        # Test ROC
        plot_multiclass_roc(y_test_bin, test_proba, "ROC - Test", f"iGAT_A_split_{split_seed}_ROC_Test.png")

        # Confusion matrix
        cm = confusion_matrix(y_test_np, pred_test, labels=[0, 1, 2])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Melanoma", "SCC", "BCC"])
        disp.plot(cmap="Blues", values_format="d")
        plt.title("Test Confusion Matrix - iGAT Experiment A")
        plt.savefig(os.path.join(stability_dir, f"iGAT_A_split_{split_seed}_Confusion_Matrix.png"), dpi=150) 
        plt.close()

        # Store performance metrics
        dataset_stability.append({"Split Seed": split_seed,
                                "Training Seed": training_seed,
                                "Test Accuracy": test_accuracy,
                                "Balanced Accuracy": balanced_accuracy,
                                "Macro F1-score": macro_f1,
                                "Weighted F1-score": weighted_f1,
                                "AUC Melanoma": auc_melanoma,
                                "AUC SCC": auc_SCC,
                                "AUC BCC": auc_BCC,
                                "Macro AUC": macro_auc,
                                "Best Validation Loss": best_val_loss,
                                "Best Epoch": best_epoch,
                                "Total Epochs": len(train_losses)})
        all_cm.append(cm.copy())
        all_train_losses.append(train_losses.copy())
        all_val_losses.append(val_losses.copy())
        all_test_prob.append(test_proba.copy())
        all_test_labels.append(y_test_np.copy())

        # Export performance metrics
        df_stability = pd.DataFrame(dataset_stability)

        df_stability.to_csv(os.path.join(stability_dir, "iGAT_A_Dataset_Stability.csv"), index=False)

        # Save numerical results for each seed
        np.savez_compressed(os.path.join(stability_dir, f"iGAT_A_split_{split_seed}_Results.npz"),
                            split_seed=split_seed,
                            training_seed=training_seed,
                            confusion_matrix=cm,
                            train_losses=np.array(train_losses),
                            val_losses=np.array(val_losses),
                            train_probs=train_proba,
                            train_labels=y_train_np,
                            val_probs=val_proba,
                            val_labels=y_val_np,
                            test_probs=test_proba,
                            test_labels=y_test_np,
                            best_epoch=best_epoch)

        print(f"Experiment A dataset stability: Split Seed {split_seed} results saved.")

    # Statistical summary of dataset stability
    df_stability = pd.DataFrame(dataset_stability)

    summary_stability = df_stability.drop(columns=["Split Seed", "Training Seed"]).agg(["mean", "std", "min", "max"]).T

    print("\n==== iGAT Experiment A: Dataset Stability ====")
    print(summary_stability.round(4))

    summary_stability.to_csv(os.path.join(stability_dir, "iGAT_A_Dataset_Stability_Summary.csv"))

if __name__ == "__main__":
    train_model()

#%% Experiment B 
import os 
import numpy as np
import tensorflow as tf
import networkx as nx
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from collections import Counter
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from Grafo_sinerror_copy import multicancer_graph2

# Directory to save iGAT results
save_dir = str(results_dir / "Experiment_B")
os.makedirs(save_dir, exist_ok=True)

# Import the layers from indedendent scrip
from GAT_layers import GATLayer

# Fixed vocabulary of node types (ensures constant features dimention)
classification_types = ["cancer", "gen", "metabolite", "microbiota", "miRNA"]
molecular_types = ["gen", "metabolite", "microbiota", "miRNA"]

def train_model():
    # Load graph 
    G = multicancer_graph2()
    nodes = sorted(G.nodes(), key=lambda x: x[0].lower())
    print("Num of nodes:", G.number_of_nodes())
    print("Num of edges:", G.number_of_edges())

    # One-hot encode the types of nodes (one-hot on molecular_types)
    node_types = [G.nodes[n]['tipo'] for n in nodes]
    type_to_idx= {t: i for i, t in enumerate(classification_types)}
    type_indices =[type_to_idx.get(t, type_to_idx["cancer"]) for t in node_types]
    X = tf.one_hot(type_indices, depth=len(classification_types), dtype=tf.float32)

    # Define the types of cancer you want to classify
    cancer_map = {"Melanoma": 0, "SCC": 1, "BCC": 2}

    # Assing labels to all nodes based on cancer connection 
    node_labels = []
    for n in nodes:
        if n in cancer_map:
            label = cancer_map[n]
        else:
            cancer_neighbors = [nbr for nbr in G.neighbors(n) if nbr in cancer_map]
            if cancer_neighbors:
                most_common = Counter(cancer_neighbors).most_common(1)[0][0]
                label = cancer_map[most_common]
            else:
                label = -1
        node_labels.append(label)

    # Filter labeled nodes 
    labeled_indices = [i for i, n in enumerate(nodes) if G.nodes[n]["tipo"] in molecular_types and node_labels[i] != -1]
    if len(labeled_indices) == 0:
        raise ValueError("There are no labeled nodes. Verify that ‘Melanoma’, ‘SCC’, ‘BCC’n exist in the graph")
    print("Molecular factors selected:", len(labeled_indices))

    # Train/test split
    # Load the same data split used in GCN
    split = np.load(splits_dir / "GCN_Experiment_B_split.npz")
    train_nodes = split["train_nodes"]
    val_nodes = split["val_nodes"]
    test_nodes = split["test_nodes"]

    # Map node names to their indices in the iGAT graph
    node_to_idx = {node: i for i, node in enumerate (nodes)}
    train_idx = [node_to_idx[n] for n in train_nodes]
    val_idx = [node_to_idx[n] for n in val_nodes]
    test_idx = [node_to_idx[n] for n in test_nodes]

    # Prepare the labels
    y_train = tf.constant([node_labels[i] for i in train_idx], dtype=tf.int32)
    y_val = tf.constant([node_labels[i] for i in val_idx], dtype=tf.int32)
    y_test = tf.constant([node_labels[i] for i in test_idx], dtype=tf.int32)

    print("\n==== iGAT Data Split ====")
    print({"Training": len(train_idx), "Validation": len(val_idx), "Testing": len(test_idx)})
    print("Total:", len(train_idx) + len(val_idx) + len(test_idx))
    print("Molecular factors:", len(labeled_indices))

    # The assertions verify that no molecular factor appears in more than one subset
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    # Diagnose potential isolated factors after cancer-edge masking
    heldout_idx = list(val_idx) + list(test_idx)
    isolated_factors = []
    for i in heldout_idx:
        factor = nodes[i]
        remaining_neighbors = [nbr for nbr in G.neighbors(factor) if G.nodes[nbr]["tipo"] != "cancer"]
        if len(remaining_neighbors) == 0:
            isolated_factors.append(factor)
    print("\n==== Experiment B: Isolation Diagnostic ====")
    print("Validation + Test factors:", len(heldout_idx))
    print("Factors with no remaining non-cancer neighbors:", len(isolated_factors))
    print("Factors retaining non-cancer neighbors:", len(heldout_idx) - len(isolated_factors))

    # Experiment B: create a graph with masked cancer association 
    G_masked = G.copy()
    removed_edges = []
    for i in heldout_idx:
        factor = nodes[i]
        cancer_neighbors = [nbr for nbr in list(G_masked.neighbors(factor)) if G_masked.nodes[nbr]["tipo"] == "cancer"]
        for cancer in cancer_neighbors:
            G_masked.remove_edge(factor, cancer)
            removed_edges.append((factor, cancer))
    print("\n==== Experiment B: Edge Maskin ====")
    print("Original edges:", G.number_of_edges())
    print("Masking edges:", G_masked.number_of_edges())
    print("Cancer-factor edges removed:", len(removed_edges))

    assert G.number_of_edges() - G_masked.number_of_edges() == len(removed_edges)

    for i in heldout_idx:
        factor = nodes[i]
        assert not any(G_masked.nodes[nbr]["tipo"] == "cancer" for nbr in G_masked.neighbors(factor))
    for u, v in G.edges():
        if G.nodes[u]["tipo"] != "cancer" and G.nodes[v]["tipo"] != "cancer":
            assert G_masked.has_edge(u,v)
            
    print("All validation and test cancer connections successfully removed")
    print("All  non-cancer interactions preserved")

    assert G_masked.number_of_nodes() == G.number_of_nodes()

    # Check the training factors still retain their original cancer connections
    for i in train_idx:
        factor = nodes[i]
        original_cancer_neighbors = {nbr for nbr in G.neighbors(factor) if G.nodes[nbr]["tipo"] == "cancer"}
        masked_cancer_neighbors = {nbr for nbr in G_masked.neighbors(factor) if G_masked.nodes[nbr]["tipo"] == "cancer"}
        assert original_cancer_neighbors == masked_cancer_neighbors
    print("All training cancer associations preserved")   

    # Matrix of adjacency
    A = nx.to_numpy_array(G_masked, nodelist=nodes) # Experiment B --> We excluded validation and test subset relationship with Melanoma, SCC and BCC.
    np.fill_diagonal(A, 1) # add self-loops allow each node to include its own information when calculating the attention weight.
    A = tf.convert_to_tensor(A, dtype=tf.float32)

    # Build model GAT 
    num_classes = len(cancer_map)
    X_input = tf.keras.Input(shape=(len(classification_types),), name='X_input')
    A_input = tf.keras.Input(shape=(None,), name='A_input')

    H1 = GATLayer(128)([X_input, A_input])
    H1 = tf.keras.layers.Dropout(0.5)(H1)
    H2 = GATLayer(64)([H1, A_input])
    H3 = tf.keras.layers.Dense(num_classes, activation="softmax")(H2)

    model = tf.keras.Model(inputs=[X_input, A_input], outputs=H3)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

    # Manual training loop
    epochs = 500

    # Initialize list for losses 
    train_losses = []
    val_losses = []

    # Early stopping configuration 
    patience = 30 # allow 30 consecutive epochs without sufficient improvement
    min_delta = 0.001 # require validation loss to improve by at least 0.001 to reset patience
    best_val_loss = float("inf")
    best_weights = None # Store the model parameters corresponding to the best validation performance. 
    best_epoch = 0
    wait = 0 

    for epoch in range(epochs):
        with tf.GradientTape() as tape:
            logits = model([X, A], training=True)
            logits_train = tf.gather(logits, train_idx)
            loss = tf.keras.losses.sparse_categorical_crossentropy(y_train, logits_train)
            loss = tf.reduce_mean(loss)
        
        grads = tape.gradient(loss, model.trainable_variables)
        model.optimizer.apply_gradients(zip(grads, model.trainable_variables))

        # Validation 
        logits_val = model([X, A], training=False) # We want to evaluate the model without applying Dropout
        logits_val = tf.gather(logits_val, val_idx)
        val_loss = tf.keras.losses.sparse_categorical_crossentropy(y_val, logits_val)
        val_loss = tf.reduce_mean(val_loss)

        train_losses.append(float(loss.numpy()))
        val_losses.append(float(val_loss.numpy()))

        # Early stopping
        current_val_loss = float(val_loss.numpy())
        if current_val_loss < best_val_loss - min_delta:
            best_val_loss = current_val_loss
            best_epoch = epoch + 1
            best_weights = model.get_weights()
            wait = 0
        else:
            wait += 1

        # Print training progress
        if epoch % 50 == 0:
            print(f"Epoch {epoch + 1}: "
                  f"Train Loss = {loss.numpy():.4f}, "
                  f"Validation Loss = {val_loss.numpy():.4f}")

        # Stop if validation loss hasn't improved    
        if wait >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

    if best_weights is not None:
        model.set_weights(best_weights)
        # Verify respored model performance
        restored_predict = model([X, A], training=False)
        restored_val_predict = tf.gather(restored_predict, val_idx)
        restored_val_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_val, restored_val_predict))
        print("Predictions shape:", restored_val_predict.shape)
        print("Validation loss shape:", restored_val_loss.shape)    
        print(f"Restored validation loss: "
              f"{float(restored_val_loss.numpy()):.4f}")
        assert np.isclose(restored_val_loss.numpy(), best_val_loss, atol=1e-5), "Restored weights do not match the saved validation loss"

    print("\n==== Early Stopping Results ====")
    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Total epochs trained:", len(train_losses))

    # Learning curves
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training loss")
    plt.plot(val_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("iGAT Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(save_dir, "iGAT_B_Learning_Curves.png"), dpi=150)
    plt.close()

    print("\n==== Experiment B: Learning History iGAT  ====")
    print("Training loss values:", len(train_losses))
    print("Validation loss values:", len(val_losses))
    assert len(train_losses) == len(val_losses)
    assert len(train_losses) <= epochs

    # Evaluation of test set
    logits = model([X, A], training=False)
    pred_all = tf.argmax(logits, axis=-1).numpy()
    pred_test = pred_all[test_idx]
    y_test_np = y_test.numpy()

    print("\n==== iGAT Experiment B: Test Evaluation")
    print("Test factoors:", len(test_idx))
    print("Predictions:", len(pred_test))
    print("True labels:", len(y_test_np))

    assert len(pred_test) == len(y_test_np) == 272

    # Accuracy on labeled nodes 
    test_accuracy = np.mean(pred_test == y_test_np)
    print("\n==== Expiment B: Test Result ====")
    print(f"\nTest accuracy {float(test_accuracy):.2f}")

    # Report for each cancer type
    print("\n Classification report (test only):")
    print(classification_report(y_test_np, pred_test, target_names=["Melanoma", "SCC", "BCC"], zero_division=0))

    # ROC curves (train and test)
    classes = ["Melanoma", "SCC", "BCC"]
    n_classes = len(classes)

    # Probabilities of the model
    proba = logits.numpy() # shape (N_nodes, 3)

    #Extrac probabilities of train and test
    train_proba = proba[train_idx]
    val_proba = proba[val_idx]
    test_proba = proba[test_idx]

    # Real labels
    y_train_np = np.array([node_labels[i]for i in train_idx])
    y_val_np = np.array([node_labels[i] for i in val_idx])
    y_test_np = np.array([node_labels[i]for i in test_idx])

    # Binarize labels for one-vs-rest ROC
    y_train_bin = label_binarize(y_train_np, classes=[0,1,2])
    y_val_bin = label_binarize(y_val_np, classes=[0,1,2])
    y_test_bin = label_binarize(y_test_np, classes=[0,1,2])

    def plot_multiclass_roc(y_true_bin, y_proba, title, filename):
        plt.figure(figsize=(8,6))
        for i in range(n_classes):
            fpr, tpr, _ =roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.3f})")
        plt.plot([0,1], [0,1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(title)
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(save_dir, filename), dpi=150)
        plt.close()

    # Train ROC
    plot_multiclass_roc(y_train_bin, train_proba, "ROC - Training", "Experiment_B_ROC_Training.png")
    # Validation ROC
    plot_multiclass_roc(y_val_bin, val_proba, "ROC - Validation", "Experiment_B_ROC_Validation.png")
    # Test ROC
    plot_multiclass_roc(y_test_bin, test_proba, "ROC - Test", "Experiment_B_ROC_Test.png")

    # Confusion matrix
    cm = confusion_matrix(y_test_np, pred_test, labels=[0, 1, 2])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Melanoma", "SCC", "BCC"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Test Confusion Matrix - iGAT Experiment B")
    plt.savefig(os.path.join(save_dir, "iGAT_cm_experimentB.png"), dpi=150)
    plt.close()

    print("✔ Script finalizado correctamente")

    # Save model GCN 
    model.save(models_dir / "iGAT_Experiment_B_train.keras")
    model.save_weights(models_dir / "iGAT_Experiment_B.weights.h5")
    print("iGAT model successfully saved to 'iGAT_Experiment_B_train.keras'")
    np.savez(splits_dir / "iGAT_Experiment_B_split.npz",
             train_nodes=np.array([nodes[i] for i in train_idx]),
             val_nodes=np.array([nodes[i] for i in val_idx]),
             test_nodes=np.array([nodes[i] for i in test_idx]))
    print("Experiment B of iGAT model and split saved.") 

if __name__ == "__main__":
    train_model()

#%% Experiment B --> MODEL STABILITY
import os 
import numpy as np
import tensorflow as tf
import networkx as nx
import pandas as pd
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, roc_auc_score, balanced_accuracy_score, f1_score)
from collections import Counter
from sklearn.preprocessing import label_binarize
from Grafo_sinerror_copy import multicancer_graph2

# Directory to save iGAT results
save_dir = str(results_dir / "Experiment_B" / "Model_Stability_10_rept")
os.makedirs(save_dir, exist_ok=True)

# Import the layers from indedendent scrip
from GAT_layers import GATLayer

# Fixed vocabulary of node types (ensures constant features dimention)
classification_types = ["cancer", "gen", "metabolite", "microbiota", "miRNA"]
molecular_types = ["gen", "metabolite", "microbiota", "miRNA"]

def train_model():
    # Load graph 
    G = multicancer_graph2()
    nodes = sorted(G.nodes(), key=lambda x: x[0].lower())
    print("Num of nodes:", G.number_of_nodes())
    print("Num of edges:", G.number_of_edges())

    # One-hot encode the types of nodes (one-hot on molecular_types)
    node_types = [G.nodes[n]['tipo'] for n in nodes]
    type_to_idx= {t: i for i, t in enumerate(classification_types)}
    type_indices =[type_to_idx.get(t, type_to_idx["cancer"]) for t in node_types]
    X = tf.one_hot(type_indices, depth=len(classification_types), dtype=tf.float32)

    # Define the types of cancer you want to classify
    cancer_map = {"Melanoma": 0, "SCC": 1, "BCC": 2}

    # Assing labels to all nodes based on cancer connection 
    node_labels = []
    for n in nodes:
        if n in cancer_map:
            label = cancer_map[n]
        else:
            cancer_neighbors = [nbr for nbr in G.neighbors(n) if nbr in cancer_map]
            if cancer_neighbors:
                most_common = Counter(cancer_neighbors).most_common(1)[0][0]
                label = cancer_map[most_common]
            else:
                label = -1
        node_labels.append(label)

    # Filter labeled nodes 
    labeled_indices = [i for i, n in enumerate(nodes) if G.nodes[n]["tipo"] in molecular_types and node_labels[i] != -1]
    if len(labeled_indices) == 0:
        raise ValueError("There are no labeled nodes. Verify that ‘Melanoma’, ‘SCC’, ‘BCC’n exist in the graph")
    print("Molecular factors selected:", len(labeled_indices))

    # Train/test split
    # Load the same data split used in GCN
    split = np.load(splits_dir / "GCN_Experiment_B_split.npz")
    train_nodes = split["train_nodes"]
    val_nodes = split["val_nodes"]
    test_nodes = split["test_nodes"]

    # Map node names to their indices in the iGAT graph
    node_to_idx = {node: i for i, node in enumerate (nodes)}
    train_idx = [node_to_idx[n] for n in train_nodes]
    val_idx = [node_to_idx[n] for n in val_nodes]
    test_idx = [node_to_idx[n] for n in test_nodes]

    # Prepare the labels
    y_train = tf.constant([node_labels[i] for i in train_idx], dtype=tf.int32)
    y_val = tf.constant([node_labels[i] for i in val_idx], dtype=tf.int32)
    y_test = tf.constant([node_labels[i] for i in test_idx], dtype=tf.int32)

    print("\n==== iGAT Data Split ====")
    print({"Training": len(train_idx), "Validation": len(val_idx), "Testing": len(test_idx)})
    print("Total:", len(train_idx) + len(val_idx) + len(test_idx))
    print("Molecular factors:", len(labeled_indices))

    # The assertions verify that no molecular factor appears in more than one subset
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    # Diagnose potential isolated factors after cancer-edge masking
    heldout_idx = list(val_idx) + list(test_idx)
    isolated_factors = []
    for i in heldout_idx:
        factor = nodes[i]
        remaining_neighbors = [nbr for nbr in G.neighbors(factor) if G.nodes[nbr]["tipo"] != "cancer"]
        if len(remaining_neighbors) == 0:
            isolated_factors.append(factor)
    print("\n==== Experiment B: Isolation Diagnostic ====")
    print("Validation + Test factors:", len(heldout_idx))
    print("Factors with no remaining non-cancer neighbors:", len(isolated_factors))
    print("Factors retaining non-cancer neighbors:", len(heldout_idx) - len(isolated_factors))

    # Experiment B: create a graph with masked cancer association 
    G_masked = G.copy()
    removed_edges = []
    for i in heldout_idx:
        factor = nodes[i]
        cancer_neighbors = [nbr for nbr in list(G_masked.neighbors(factor)) if G_masked.nodes[nbr]["tipo"] == "cancer"]
        for cancer in cancer_neighbors:
            G_masked.remove_edge(factor, cancer)
            removed_edges.append((factor, cancer))
    print("\n==== Experiment B: Edge Maskin ====")
    print("Original edges:", G.number_of_edges())
    print("Masking edges:", G_masked.number_of_edges())
    print("Cancer-factor edges removed:", len(removed_edges))

    assert G.number_of_edges() - G_masked.number_of_edges() == len(removed_edges)

    for i in heldout_idx:
        factor = nodes[i]
        assert not any(G_masked.nodes[nbr]["tipo"] == "cancer" for nbr in G_masked.neighbors(factor))
    for u, v in G.edges():
        if G.nodes[u]["tipo"] != "cancer" and G.nodes[v]["tipo"] != "cancer":
            assert G_masked.has_edge(u,v)
            
    print("All validation and test cancer connections successfully removed")
    print("All  non-cancer interactions preserved")

    assert G_masked.number_of_nodes() == G.number_of_nodes()

    # Check the training factors still retain their original cancer connections
    for i in train_idx:
        factor = nodes[i]
        original_cancer_neighbors = {nbr for nbr in G.neighbors(factor) if G.nodes[nbr]["tipo"] == "cancer"}
        masked_cancer_neighbors = {nbr for nbr in G_masked.neighbors(factor) if G_masked.nodes[nbr]["tipo"] == "cancer"}
        assert original_cancer_neighbors == masked_cancer_neighbors
    print("All training cancer associations preserved")   

    # Matrix of adjacency
    A = nx.to_numpy_array(G_masked, nodelist=nodes) # Experiment B --> We excluded validation and test subset relationship with Melanoma, SCC and BCC.
    np.fill_diagonal(A, 1) # add self-loops allow each node to include its own information when calculating the attention weight.
    A = tf.convert_to_tensor(A, dtype=tf.float32)

    # Model Stability
    seeds = list(range(40, 50))
    model_stability = []
    # Store results 
    all_cm = [] # cunfusion matrices
    all_train_losses = [] # learning history
    all_val_losses = [] # learning history
    all_test_prob = [] # test probabilities 
    all_test_labels = [] # test labels

    # Directory for model stability results
    stability_dir = os.path.join(save_dir, "Model_Stability_Experiment_B")
    os.makedirs(stability_dir, exist_ok=True)
    
    for seed in seeds:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        print(f"\n==== Model Stability: Seed {seed} ====")

        # Build model GAT 
        num_classes = len(cancer_map)
        X_input = tf.keras.Input(shape=(len(classification_types),), name='X_input')
        A_input = tf.keras.Input(shape=(None,), name='A_input')

        H1 = GATLayer(128)([X_input, A_input])
        H1 = tf.keras.layers.Dropout(0.5)(H1)
        H2 = GATLayer(64)([H1, A_input])
        H3 = tf.keras.layers.Dense(num_classes, activation="softmax")(H2)

        model = tf.keras.Model(inputs=[X_input, A_input], outputs=H3)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

        # Manual training loop
        epochs = 500

        # Initialize list for losses 
        train_losses = []
        val_losses = []

        # Early stopping configuration 
        patience = 30 # allow 30 consecutive epochs without sufficient improvement
        min_delta = 0.001 # require validation loss to improve by at least 0.001 to reset patience
        best_val_loss = float("inf")
        best_weights = None # Store the model parameters corresponding to the best validation performance. 
        best_epoch = 0
        wait = 0 

        for epoch in range(epochs):
            with tf.GradientTape() as tape:
                logits = model([X, A], training=True)
                logits_train = tf.gather(logits, train_idx)
                loss = tf.keras.losses.sparse_categorical_crossentropy(y_train, logits_train)
                loss = tf.reduce_mean(loss)
            
            grads = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(grads, model.trainable_variables))

            # Validation 
            logits_val = model([X, A], training=False) # We want to evaluate the model without applying Dropout
            logits_val = tf.gather(logits_val, val_idx)
            val_loss = tf.keras.losses.sparse_categorical_crossentropy(y_val, logits_val)
            val_loss = tf.reduce_mean(val_loss)

            train_losses.append(float(loss.numpy()))
            val_losses.append(float(val_loss.numpy()))

            # Early stopping
            current_val_loss = float(val_loss.numpy())
            if current_val_loss < best_val_loss - min_delta:
                best_val_loss = current_val_loss
                best_epoch = epoch + 1
                best_weights = model.get_weights()
                wait = 0
            else:
                wait += 1

            # Print training progress
            if epoch % 50 == 0:
                print(f"Epoch {epoch + 1}: "
                    f"Train Loss = {loss.numpy():.4f}, "
                    f"Validation Loss = {val_loss.numpy():.4f}")

            # Stop if validation loss hasn't improved    
            if wait >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        if best_weights is not None:
            model.set_weights(best_weights)
            # Verify respored model performance
            restored_predict = model([X, A], training=False)
            restored_val_predict = tf.gather(restored_predict, val_idx)
            restored_val_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_val, restored_val_predict))
            print("Predictions shape:", restored_val_predict.shape)
            print("Validation loss shape:", restored_val_loss.shape)    
            print(f"Restored validation loss: "
                f"{float(restored_val_loss.numpy()):.4f}")
            assert np.isclose(restored_val_loss.numpy(), best_val_loss, atol=1e-5), "Restored weights do not match the saved validation loss"

        print("\n==== Early Stopping Results ====")
        print("Best epoch:", best_epoch)
        print(f"Best validation loss: {best_val_loss:.4f}")
        print("Total epochs trained:", len(train_losses))

        # Learning curves
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training loss")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-entropy loss")
        plt.title("iGAT Training and Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(stability_dir, f"iGAT_B_seed_{seed}_Learning_Curves.png"), dpi=150)
        plt.close()

        print("\n==== Experiment B: Learning History iGAT  ====")
        print("Training loss values:", len(train_losses))
        print("Validation loss values:", len(val_losses))
        assert len(train_losses) == len(val_losses)
        assert len(train_losses) <= epochs

        # Evaluation of test set
        logits = model([X, A], training=False)
        pred_all = tf.argmax(logits, axis=-1).numpy()
        pred_test = pred_all[test_idx]
        y_test_np = y_test.numpy()

        print("\n==== iGAT Experiment B: Test Evaluation")
        print("Test factoors:", len(test_idx))
        print("Predictions:", len(pred_test))
        print("True labels:", len(y_test_np))

        assert len(pred_test) == len(y_test_np) == 272

        # Accuracy on labeled nodes 
        test_accuracy = np.mean(pred_test == y_test_np)
        balanced_accuracy = balanced_accuracy_score(y_test_np, pred_test)
        macro_f1 = f1_score(y_test_np, pred_test, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test_np, pred_test, average="weighted", zero_division=0)

        print("\n==== Expiment B: Test Result ====")
        print(f"Tets Accuracy: {test_accuracy:.4f}")
        print(f"Balanced Accusracy: {balanced_accuracy:.4f}")
        print(f"Macro F1-score: {macro_f1:.4f}")
        print(f"Weighted F1-score: {weighted_f1:.4f}")

        # Report for each cancer type
        print("\n Classification report (test only):")
        print(classification_report(y_test_np, pred_test, labels=[0, 1, 2], target_names=["Melanoma", "SCC", "BCC"], zero_division=0))

        # ROC curves (train and test)
        classes = ["Melanoma", "SCC", "BCC"]
        n_classes = len(classes)

        # Probabilities of the model
        proba = logits.numpy() # shape (N_nodes, 3)

        #Extrac probabilities of train and test
        train_proba = proba[train_idx]
        val_proba = proba[val_idx]
        test_proba = proba[test_idx]

        # Real labels
        y_train_np = np.array([node_labels[i]for i in train_idx])
        y_val_np = np.array([node_labels[i] for i in val_idx])
        y_test_np = np.array([node_labels[i]for i in test_idx])

        # Binarize labels for one-vs-rest ROC
        y_train_bin = label_binarize(y_train_np, classes=[0,1,2])
        y_val_bin = label_binarize(y_val_np, classes=[0,1,2])
        y_test_bin = label_binarize(y_test_np, classes=[0,1,2])

        # Calculate test AUC for each cancer subtype
        auc_melanoma = roc_auc_score(y_test_bin[:, 0], test_proba[:, 0])
        auc_SCC = roc_auc_score(y_test_bin[:, 1], test_proba[:, 1])
        auc_BCC = roc_auc_score(y_test_bin[:, 2], test_proba[:, 2])
        # Macro-average AUC
        macro_auc = np.mean([auc_melanoma, auc_SCC, auc_BCC])        

        def plot_multiclass_roc(y_true_bin, y_proba, title, filename):
            plt.figure(figsize=(8,6))
            for i in range(n_classes):
                fpr, tpr, _ =roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.3f})")
            plt.plot([0,1], [0,1], "k--", lw=1)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(title)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(stability_dir, filename), dpi=150)
            plt.close()

        # Train ROC
        plot_multiclass_roc(y_train_bin, train_proba, "ROC - Training", f"iGAT_B_seed_{seed}_ROC_Training.png")
        # Validation ROC
        plot_multiclass_roc(y_val_bin, val_proba, "ROC - Validation", f"iGAT_B_seed_{seed}_ROC_Validation.png")
        # Test ROC
        plot_multiclass_roc(y_test_bin, test_proba, "ROC - Test", f"iGAT_B_seed_{seed}_ROC_Test.png")

        # Confusion matrix
        cm = confusion_matrix(y_test_np, pred_test, labels=[0, 1, 2])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Melanoma", "SCC", "BCC"])
        disp.plot(cmap="Blues", values_format="d")
        plt.title("Test Confusion Matrix - iGAT Experiment B")
        plt.savefig(os.path.join(stability_dir, f"iGAT_B_seed_{seed}_Confusion_Matrix.png"), dpi=150) 
        plt.close()

        # Store performance metrics
        model_stability.append({"Seed": seed,
                               "Test Accuracy": test_accuracy,
                               "Balanced Accuracy": balanced_accuracy,
                               "Macro F1-score": macro_f1,
                                "Weighted F1-score": weighted_f1,
                                "AUC Melanoma": auc_melanoma,
                                "AUC SCC": auc_SCC,
                                "AUC BCC": auc_BCC,
                                "Macro AUC": macro_auc,
                                "Best Validation Loss": best_val_loss,
                                "Best Epoch": best_epoch,
                                "Total Epochs": len(train_losses),
                                "Removed Edges": len(removed_edges),
                                "Isolated Factors": len(isolated_factors)})
        
        all_cm.append(cm.copy())
        all_train_losses.append(train_losses.copy())
        all_val_losses.append(val_losses.copy())
        all_test_prob.append(test_proba.copy())
        all_test_labels.append(y_test_np.copy())

        # Export performance metrics
        df_stability = pd.DataFrame(model_stability)

        df_stability.to_csv(os.path.join(stability_dir, "iGAT_B_Model_Stability.csv"), index=False)

        # Save numerical results for each seed
        np.savez_compressed(os.path.join(stability_dir, f"iGAT_B_seed_{seed}_Results.npz"),
                            seed=seed,
                            confusion_matrix=cm,
                            train_losses=np.array(train_losses),
                            val_losses=np.array(val_losses),
                            train_probs=train_proba,
                            train_labels=y_train_np,
                            val_probs=val_proba,
                            val_labels=y_val_np,
                            test_probs=test_proba,
                            test_labels=y_test_np,
                            best_epoch=best_epoch)

        print(f"Experiment B model stability: Seed {seed} results saved.")

    # Statistical summary of model stability
    df_stability = pd.DataFrame(model_stability)

    summary_stability = df_stability.drop(columns=["Seed"]).agg(["mean", "std", "min", "max"]).T

    print("\n==== iGAT Experiment B: Model Stability ====")
    print(summary_stability.round(4))

    summary_stability.to_csv(os.path.join(stability_dir, "iGAT_B_Model_Stability_Summary.csv"))

if __name__ == "__main__":
    train_model()

#%% Experiment B --> DATASET STABILITY
import os 
import numpy as np
import tensorflow as tf
import networkx as nx
import pandas as pd
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, roc_auc_score, balanced_accuracy_score, f1_score)
from collections import Counter
from sklearn.preprocessing import label_binarize
from Grafo_sinerror_copy import multicancer_graph2

# Directory to save iGAT results
save_dir = str(results_dir / "Experiment_B" / "Dataset_Stability_10_rept")
os.makedirs(save_dir, exist_ok=True)

# Import the layers from indedendent scrip
from GAT_layers import GATLayer

# Fixed vocabulary of node types (ensures constant features dimention)
classification_types = ["cancer", "gen", "metabolite", "microbiota", "miRNA"]
molecular_types = ["gen", "metabolite", "microbiota", "miRNA"]

def train_model():
    # Load graph 
    G = multicancer_graph2()
    nodes = sorted(G.nodes(), key=lambda x: x[0].lower())
    print("Num of nodes:", G.number_of_nodes())
    print("Num of edges:", G.number_of_edges())

    # One-hot encode the types of nodes (one-hot on molecular_types)
    node_types = [G.nodes[n]['tipo'] for n in nodes]
    type_to_idx= {t: i for i, t in enumerate(classification_types)}
    type_indices =[type_to_idx.get(t, type_to_idx["cancer"]) for t in node_types]
    X = tf.one_hot(type_indices, depth=len(classification_types), dtype=tf.float32)

    # Define the types of cancer you want to classify
    cancer_map = {"Melanoma": 0, "SCC": 1, "BCC": 2}

    # Assing labels to all nodes based on cancer connection 
    node_labels = []
    for n in nodes:
        if n in cancer_map:
            label = cancer_map[n]
        else:
            cancer_neighbors = [nbr for nbr in G.neighbors(n) if nbr in cancer_map]
            if cancer_neighbors:
                most_common = Counter(cancer_neighbors).most_common(1)[0][0]
                label = cancer_map[most_common]
            else:
                label = -1
        node_labels.append(label)

    # Filter labeled nodes 
    labeled_indices = [i for i, n in enumerate(nodes) if G.nodes[n]["tipo"] in molecular_types and node_labels[i] != -1]
    if len(labeled_indices) == 0:
        raise ValueError("There are no labeled nodes. Verify that ‘Melanoma’, ‘SCC’, ‘BCC’n exist in the graph")
    print("Molecular factors selected:", len(labeled_indices))

    # Dataset Stability
    split_seeds = list(range(40, 50))
    training_seed = 42
    dataset_stability = []
    # Store results 
    all_cm = [] # cunfusion matrices
    all_train_losses = [] # learning history
    all_val_losses = [] # learning history
    all_test_prob = [] # test probabilities 
    all_test_labels = [] # test labels

    # Directory for dataset stability results
    stability_dir = os.path.join(save_dir, "Dataset_Stability_Experiment_B")
    os.makedirs(stability_dir, exist_ok=True)

    # Shared dataset partitions generated by GCN_A
    split_dir = splits_dir
    # Map node names to their indices in the iGAT graph
    node_to_idx = {node: i for i, node in enumerate (nodes)}

    for split_seed in split_seeds:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(training_seed)
        print(f"\n==== Dataset Stability: Split Seed {split_seed} ====")
        print(f"Training Seed: {training_seed}")
    
        # Load the same dataset partitions use before in GCN_A
        split = np.load(os.path.join(split_dir, f"Dataset_Split_Seed_{split_seed}.npz"), allow_pickle=True)
    
        # Prepare labels 
        train_nodes = split["train_nodes"]
        val_nodes = split["val_nodes"]
        test_nodes = split["test_nodes"]

        train_idx = [node_to_idx[n] for n in train_nodes]
        val_idx = [node_to_idx[n] for n in val_nodes]
        test_idx = [node_to_idx[n] for n in test_nodes]

        y_train = tf.constant([node_labels[i] for i in train_idx], dtype=tf.int32)
        y_val = tf.constant([node_labels[i] for i in val_idx], dtype=tf.int32)
        y_test = tf.constant([node_labels[i] for i in test_idx], dtype=tf.int32)

        # The assertions verify that no molecular factor appears in more than one subset
        assert len(set(train_idx) & set(val_idx)) == 0
        assert len(set(train_idx) & set(test_idx)) == 0
        assert len(set(val_idx) & set(test_idx)) == 0
        assert (set(train_idx) | set(val_idx) | set(test_idx)) == set(labeled_indices)

        print("\n==== Data Split ====")
        print({"Training:": len(train_idx), "Validation:": len(val_idx), "Testing:": len(test_idx)})
        print("Total:", len(train_idx) + len(val_idx) + len(test_idx))
        print("Molecular factors:", len(labeled_indices))
        print("Dataset partitions successfully verified")     

        # Diagnose potential isolated factors after cancer-edge masking
        heldout_idx = list(val_idx) + list(test_idx)
        isolated_factors = []
        for i in heldout_idx:
            factor = nodes[i]
            remaining_neighbors = [nbr for nbr in G.neighbors(factor) if G.nodes[nbr]["tipo"] != "cancer"]
            if len(remaining_neighbors) == 0:
                isolated_factors.append(factor)
        print("\n==== Experiment B: Isolation Diagnostic ====")
        print("Validation + Test factors:", len(heldout_idx))
        print("Factors with no remaining non-cancer neighbors:", len(isolated_factors))
        print("Factors retaining non-cancer neighbors:", len(heldout_idx) - len(isolated_factors))

        # Experiment B: create a graph with masked cancer association 
        G_masked = G.copy()
        removed_edges = []
        for i in heldout_idx:
            factor = nodes[i]
            cancer_neighbors = [nbr for nbr in list(G_masked.neighbors(factor)) if G_masked.nodes[nbr]["tipo"] == "cancer"]
            for cancer in cancer_neighbors:
                G_masked.remove_edge(factor, cancer)
                removed_edges.append((factor, cancer))
        print("\n==== Experiment B: Edge Maskin ====")
        print("Original edges:", G.number_of_edges())
        print("Masking edges:", G_masked.number_of_edges())
        print("Cancer-factor edges removed:", len(removed_edges))

        assert G.number_of_edges() - G_masked.number_of_edges() == len(removed_edges)

        for i in heldout_idx:
            factor = nodes[i]
            assert not any(G_masked.nodes[nbr]["tipo"] == "cancer" for nbr in G_masked.neighbors(factor))
        for u, v in G.edges():
            if G.nodes[u]["tipo"] != "cancer" and G.nodes[v]["tipo"] != "cancer":
                assert G_masked.has_edge(u,v)
                
        print("All validation and test cancer connections successfully removed")
        print("All  non-cancer interactions preserved")

        assert G_masked.number_of_nodes() == G.number_of_nodes()

        # Check the training factors still retain their original cancer connections
        for i in train_idx:
            factor = nodes[i]
            original_cancer_neighbors = {nbr for nbr in G.neighbors(factor) if G.nodes[nbr]["tipo"] == "cancer"}
            masked_cancer_neighbors = {nbr for nbr in G_masked.neighbors(factor) if G_masked.nodes[nbr]["tipo"] == "cancer"}
            assert original_cancer_neighbors == masked_cancer_neighbors
        print("All training cancer associations preserved")   

        # Matrix of adjacency
        A = nx.to_numpy_array(G_masked, nodelist=nodes) # Experiment B --> We excluded validation and test subset relationship with Melanoma, SCC and BCC.
        np.fill_diagonal(A, 1) # add self-loops allow each node to include its own information when calculating the attention weight.
        A = tf.convert_to_tensor(A, dtype=tf.float32)

        # Build model GAT 
        num_classes = len(cancer_map)
        X_input = tf.keras.Input(shape=(len(classification_types),), name='X_input')
        A_input = tf.keras.Input(shape=(None,), name='A_input')

        H1 = GATLayer(128)([X_input, A_input])
        H1 = tf.keras.layers.Dropout(0.5)(H1)
        H2 = GATLayer(64)([H1, A_input])
        H3 = tf.keras.layers.Dense(num_classes, activation="softmax")(H2)

        model = tf.keras.Model(inputs=[X_input, A_input], outputs=H3)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

        # Manual training loop
        epochs = 500

        # Initialize list for losses 
        train_losses = []
        val_losses = []

        # Early stopping configuration 
        patience = 30 # allow 30 consecutive epochs without sufficient improvement
        min_delta = 0.001 # require validation loss to improve by at least 0.001 to reset patience
        best_val_loss = float("inf")
        best_weights = None # Store the model parameters corresponding to the best validation performance. 
        best_epoch = 0
        wait = 0 

        for epoch in range(epochs):
            with tf.GradientTape() as tape:
                logits = model([X, A], training=True)
                logits_train = tf.gather(logits, train_idx)
                loss = tf.keras.losses.sparse_categorical_crossentropy(y_train, logits_train)
                loss = tf.reduce_mean(loss)
                
            grads = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(grads, model.trainable_variables))

            # Validation 
            logits_val = model([X, A], training=False) # We want to evaluate the model without applying Dropout
            logits_val = tf.gather(logits_val, val_idx)
            val_loss = tf.keras.losses.sparse_categorical_crossentropy(y_val, logits_val)
            val_loss = tf.reduce_mean(val_loss)

            train_losses.append(float(loss.numpy()))
            val_losses.append(float(val_loss.numpy()))

            # Early stopping
            current_val_loss = float(val_loss.numpy())
            if current_val_loss < best_val_loss - min_delta:
                best_val_loss = current_val_loss
                best_epoch = epoch + 1
                best_weights = model.get_weights()
                wait = 0
            else:
                wait += 1

            # Print training progress
            if epoch % 50 == 0:
                print(f"Epoch {epoch + 1}: "
                    f"Train Loss = {loss.numpy():.4f}, "
                    f"Validation Loss = {val_loss.numpy():.4f}")

            # Stop if validation loss hasn't improved    
            if wait >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        if best_weights is not None:
            model.set_weights(best_weights)
            # Verify respored model performance
            restored_predict = model([X, A], training=False)
            restored_val_predict = tf.gather(restored_predict, val_idx)
            restored_val_loss = tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(y_val, restored_val_predict))
            print("Predictions shape:", restored_val_predict.shape)
            print("Validation loss shape:", restored_val_loss.shape)    
            print(f"Restored validation loss: "
                f"{float(restored_val_loss.numpy()):.4f}")
            assert np.isclose(restored_val_loss.numpy(), best_val_loss, atol=1e-5), "Restored weights do not match the saved validation loss"

        print("\n==== Early Stopping Results ====")
        print("Best epoch:", best_epoch)
        print(f"Best validation loss: {best_val_loss:.4f}")
        print("Total epochs trained:", len(train_losses))

        # Learning curves
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training loss")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-entropy loss")
        plt.title("iGAT Training and Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(stability_dir, f"iGAT_B_split_{split_seed}_Learning_Curves.png"), dpi=150)
        plt.close()

        print("\n==== Experiment B: Learning History iGAT  ====")
        print("Training loss values:", len(train_losses))
        print("Validation loss values:", len(val_losses))
        assert len(train_losses) == len(val_losses)
        assert len(train_losses) <= epochs

        # Evaluation of test set
        logits = model([X, A], training=False)
        pred_all = tf.argmax(logits, axis=-1).numpy()
        pred_test = pred_all[test_idx]
        y_test_np = y_test.numpy()

        print("\n==== iGAT Experiment B: Test Evaluation")
        print("Test factoors:", len(test_idx))
        print("Predictions:", len(pred_test))
        print("True labels:", len(y_test_np))

        assert len(pred_test) == len(y_test_np) == 272

        # Accuracy on labeled nodes 
        test_accuracy = np.mean(pred_test == y_test_np)
        balanced_accuracy = balanced_accuracy_score(y_test_np, pred_test)
        macro_f1 = f1_score(y_test_np, pred_test, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test_np, pred_test, average="weighted", zero_division=0)

        print("\n==== Expiment B: Test Result ====")
        print(f"Tets Accuracy: {test_accuracy:.4f}")
        print(f"Balanced Accusracy: {balanced_accuracy:.4f}")
        print(f"Macro F1-score: {macro_f1:.4f}")
        print(f"Weighted F1-score: {weighted_f1:.4f}")

        # Report for each cancer type
        print("\n Classification report (test only):")
        print(classification_report(y_test_np, pred_test, labels=[0, 1, 2], target_names=["Melanoma", "SCC", "BCC"], zero_division=0))

        # ROC curves (train and test)
        classes = ["Melanoma", "SCC", "BCC"]
        n_classes = len(classes)

        # Probabilities of the model
        proba = logits.numpy() # shape (N_nodes, 3)

        #Extrac probabilities of train and test
        train_proba = proba[train_idx]
        val_proba = proba[val_idx]
        test_proba = proba[test_idx]

        # Real labels
        y_train_np = np.array([node_labels[i]for i in train_idx])
        y_val_np = np.array([node_labels[i] for i in val_idx])
        y_test_np = np.array([node_labels[i]for i in test_idx])

        # Binarize labels for one-vs-rest ROC
        y_train_bin = label_binarize(y_train_np, classes=[0,1,2])
        y_val_bin = label_binarize(y_val_np, classes=[0,1,2])
        y_test_bin = label_binarize(y_test_np, classes=[0,1,2])

        # Calculate test AUC for each cancer subtype
        auc_melanoma = roc_auc_score(y_test_bin[:, 0], test_proba[:, 0])
        auc_SCC = roc_auc_score(y_test_bin[:, 1], test_proba[:, 1])
        auc_BCC = roc_auc_score(y_test_bin[:, 2], test_proba[:, 2])
        # Macro-average AUC
        macro_auc = np.mean([auc_melanoma, auc_SCC, auc_BCC])        

        def plot_multiclass_roc(y_true_bin, y_proba, title, filename):
            plt.figure(figsize=(8,6))
            for i in range(n_classes):
                fpr, tpr, _ =roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f"{classes[i]} (AUC = {roc_auc:.3f})")
            plt.plot([0,1], [0,1], "k--", lw=1)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(title)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(stability_dir, filename), dpi=150)
            plt.close()

        # Train ROC
        plot_multiclass_roc(y_train_bin, train_proba, "ROC - Training", f"iGAT_B_split_{split_seed}_ROC_Training.png")
        # Validation ROC
        plot_multiclass_roc(y_val_bin, val_proba, "ROC - Validation", f"iGAT_B_split_{split_seed}_ROC_Validation.png")
        # Test ROC
        plot_multiclass_roc(y_test_bin, test_proba, "ROC - Test", f"iGAT_B_split_{split_seed}_ROC_Test.png")

        # Confusion matrix
        cm = confusion_matrix(y_test_np, pred_test, labels=[0, 1, 2])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Melanoma", "SCC", "BCC"])
        disp.plot(cmap="Blues", values_format="d")
        plt.title("Test Confusion Matrix - iGAT Experiment B")
        plt.savefig(os.path.join(stability_dir, f"iGAT_B_split_{split_seed}_Confusion_Matrix.png"), dpi=150) 
        plt.close()

        # Store performance metrics
        dataset_stability.append({"Split Seed": split_seed,
                                    "Training Seed": training_seed,
                                    "Test Accuracy": test_accuracy,
                                    "Balanced Accuracy": balanced_accuracy,
                                    "Macro F1-score": macro_f1,
                                    "Weighted F1-score": weighted_f1,
                                    "AUC Melanoma": auc_melanoma,
                                    "AUC SCC": auc_SCC,
                                    "AUC BCC": auc_BCC,
                                    "Macro AUC": macro_auc,
                                    "Best Validation Loss": best_val_loss,
                                    "Best Epoch": best_epoch,
                                    "Total Epochs": len(train_losses),
                                    "Removed Edges": len(removed_edges),
                                    "Isolated Factors": len(isolated_factors)})
        
        all_cm.append(cm.copy())
        all_train_losses.append(train_losses.copy())
        all_val_losses.append(val_losses.copy())
        all_test_prob.append(test_proba.copy())
        all_test_labels.append(y_test_np.copy())

        # Export performance metrics
        df_stability = pd.DataFrame(dataset_stability)

        df_stability.to_csv(os.path.join(stability_dir, "iGAT_B_Dataset_Stability.csv"), index=False)

        # Save numerical results for each seed
        np.savez_compressed(os.path.join(stability_dir, f"iGAT_B_split_{split_seed}_Results.npz"),
                            split_seed=split_seed,
                            training_seed=training_seed,
                            confusion_matrix=cm,
                            train_losses=np.array(train_losses),
                            val_losses=np.array(val_losses),
                            train_probs=train_proba,
                            train_labels=y_train_np,
                            val_probs=val_proba,
                            val_labels=y_val_np,
                            test_probs=test_proba,
                            test_labels=y_test_np,
                            best_epoch=best_epoch)

        print(f"Experiment B dataset stability: Split Seed {split_seed} results saved.")

    # Statistical summary of dataset stability
    df_stability = pd.DataFrame(dataset_stability)

    summary_stability = df_stability.drop(columns=["Split Seed", "Training Seed"]).agg(["mean", "std", "min", "max"]).T

    print("\n==== iGAT Experiment B: Dataset Stability ====")
    print(summary_stability.round(4))

    summary_stability.to_csv(os.path.join(stability_dir, "iGAT_B_Dataset_Stability_Summary.csv"))

if __name__ == "__main__":
    train_model()

#%%
# python iGAT_training.py
