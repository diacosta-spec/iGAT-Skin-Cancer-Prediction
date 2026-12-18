import tensorflow as tf 
import networkx as nx 
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re
from math import log
from pathlib import Path
from tensorflow.keras.models import load_model 
from sklearn.metrics import classification_report
from collections import Counter 

# from GAT_model_inductive_copy import GATLayer
from Grafo_sinerror_copy import multicancer_graph2
# Custom GAT Layer 
from GAT_layers import GATLayer

# Project directories (input data and generated files remain local)
Project_dir = Path(__file__).resolve().parent
data_dir = Project_dir / "data"
models_dir = Project_dir / "models"
results_dir = Project_dir / "results"

# Load training model 
model_path = models_dir / "iGAT_Experiment_A_train.keras"
model = load_model(model_path, custom_objects={"GATLayer": GATLayer}, compile=False)
print("iGAT model loaded successfully")


# Add new node if not in the graph 
def add_node_if_new(G, node_id, node_type):
    meta_map = {"gen": "GENE_HUB",
                "metabolite": "METABOLITE_HUB",
                "microbiota": "MICROBIOTA_HUB",
                "miRNA": "MIRNA_HUB"}
    if node_type not in meta_map:
        raise ValueError(f"Unknown type for {node_id}: {node_type}")
        
    if node_id not in G:
        hub = meta_map[node_type]
        if hub not in G:
            raise ValueError(f"Hub node {hub} not found")
        G.add_node(node_id, tipo=node_type)
        G.add_edge(node_id, hub)
    elif G.nodes[node_id]["tipo"] != node_type:
            raise ValueError(f"Type mismach for {node_id}")
    return G

# Prepare model inputs 
def prepare_input(G):
    nodes = sorted(G.nodes(), key=lambda x: str(x).lower())
    node_types = [G.nodes[n]['tipo'] for n in nodes]
    molecular_types = ["cancer", "gen", "metabolite", "microbiota", "miRNA"]
    type_to_idx= {t: i for i, t in enumerate(molecular_types)}

    type_indices = [type_to_idx["cancer"] if t == "meta" else type_to_idx[t] for t in node_types]
    X = tf.one_hot(type_indices, depth=len(molecular_types), dtype=tf.float32)
    A = nx.to_numpy_array(G, nodelist=nodes)
    np.fill_diagonal(A, 1)
    A = tf.convert_to_tensor(A, dtype= tf.float32)
    return X, A, nodes

# Predict cancer type 
def predict_cancer(risk_factors, G):
    G = G.copy()

    # Add new nodes 
    for node, node_type in risk_factors.items():
        G = add_node_if_new(G, node, node_type=node_type)
    
    # Prepare inputs
    X, A, updated_nodes = prepare_input(G)

    # Run model 
    predictions = model([X, A], training=False).numpy() #we change False for True to able the dropout
   

    #Extract predictions 
    cancer_types =["Melanoma", "SCC", "BCC"] 
    results = {}

    for node in risk_factors:
        idx = updated_nodes.index(node)
        probs = predictions[idx]
        pred_class = cancer_types[int(np.argmax(probs))]
        results[node] = {
            "Melanoma": float(probs[0]),
            "SCC": float(probs[1]),
            "BCC": float(probs[2]),
            "Prediction": pred_class
         }
    return results

# Predictive analysis configuration (run all distributions and repetitions)
model_name = "iGAT_A"

input_file = data_dir / "Factors.xlsx"
reference_file = data_dir / "Factors_news.xlsx"

# Output directories 
save_dir = results_dir / "Predictive_Analysis_Results" / model_name
pie_dir = save_dir / "Pie_Charts"
report_dir = save_dir / "Classification_Reports"

save_dir.mkdir(parents=True, exist_ok=True)
pie_dir.mkdir(parents=True, exist_ok=True)
report_dir.mkdir(parents=True, exist_ok=True)

# Execution
def evaluate_experiment(sheet_name, excel_file):
    # Load risk factors from Excel (list)
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    risk_factors = dict(zip(df["Factor"], df["Type_factor"]))
    if df[["Factor", "Type_factor"]].isna().any().any():
        raise ValueError(f"Missing values in {sheet_name}")   
    
    if df["Factor"].duplicated().any():
        raise ValueError(f"Duplicated factors in {sheet_name}") 

    # Load table of new factors 
    df_new = pd.read_excel(reference_file)
    true_map = dict(zip(df_new["Factor"], df_new["True_classes"]))

    # Load graph for detection of know factors
    G = multicancer_graph2()
    cancer_types =["Melanoma", "SCC", "BCC"] 

    # Build risk factors dictionary )cancer mapping --> know + new)
    factor_to_cancers ={}
    for node in G.nodes():
        if G.nodes[node]["tipo"] != "cancer":
            cancer_neighbors = [nbr for nbr in G.neighbors(node) if G.nodes[nbr]["tipo"] == "cancer"]
            factor_to_cancers[node] = cancer_neighbors

    for factor, classes in true_map.items():
        if pd.isna(classes):
            continue
        reference_classes = list(dict.fromkeys(c.strip()for c in str(classes).split(",")))
        if not all(c in cancer_types for c in reference_classes):
            raise ValueError(f"Invalid reference classes for {factor}")
        if factor not in G:
            factor_to_cancers[factor] = reference_classes

    unique_factors = {f for f, cl in factor_to_cancers.items() if len(cl) ==1}
    shared_factors = {f for f, cl in factor_to_cancers.items() if len(cl) >1}
    
    # Predict cancer types
    output = predict_cancer(risk_factors, G)

    # Metrcs evaluation
    total = 0 
    correct_binary = 0
    correct_strict = 0

    y_true = []
    y_pred = []

    prob_media_list = []
    entropy_list = []
    confidence_gap_list = []

    entropy_unique = []
    entropy_shared = []

    confidence_gap_unique = []
    confidence_gap_shared = []

    labeled_total = 0
    new_labeled_total = 0
    new_correct = 0
    rows = []

    print("\n--- Evaluation of predictive model ---")
    for node, prob in output.items():
        pred_class = prob["Prediction"].replace("Most probable cancer type: ", "")
        probs = np.array([prob["Melanoma"], prob["SCC"], prob["BCC"]])

        # Determine true classes 
        true_class = factor_to_cancers.get(node, [])
        newly = node not in G
        if true_class:
            labeled_total +=1
            if newly:
                new_labeled_total += 1
                new_correct += int(pred_class in true_class)

        # Evaluation
        
        total += 1

        # Binary correct 
        if pred_class in true_class:
            correct_binary += 1

        # Strict correct (only single-class true)
        if len(true_class) == 1 and pred_class == true_class[0]:
            correct_strict += 1
        
        # Classification reports 
        if len(true_class) == 1:
            y_true.append(cancer_types.index(true_class[0]))
            y_pred.append(cancer_types.index(pred_class))

        # Probability media
        idx = [cancer_types.index(c) for c in true_class if c in cancer_types]
        if len(true_class) > 0 and idx:
            prob_media = max(probs[i] for i in idx) 
        else:
            prob_media = np.nan
        
        prob_media_list.append(prob_media)

        # Entropy
        entropy = max(0.0, -sum(p * log(p + 1e-12) for p in probs))
        entropy_list.append(entropy)

        # Confidence Gap 
        sorted_probs = np.sort(probs)
        confidence_gap = sorted_probs[-1] - sorted_probs[-2]
        confidence_gap_list.append(confidence_gap)

        # Unique vs Shared
        if node in unique_factors:
            entropy_unique.append(entropy)
            confidence_gap_unique.append(confidence_gap)
        elif node in shared_factors:
            entropy_shared.append(entropy)
            confidence_gap_shared.append(confidence_gap)

    # Print metrics 
        rows.append([node, pred_class, ", ".join(true_class), probs[0], probs[1], probs[2], prob_media, entropy, confidence_gap])
    df_results = pd.DataFrame(rows, columns=["Factor", "Predicted_class", "True_class", "Prob_Melanoma", "Prob_SCC", "Prob_BCC", "Max_Reference_Probability", "Entropy", "Confidence_Gap"])
    df_results["Is_new"] = df_results["Factor"].map(lambda factor: factor not in G)
    print(df_results)

    # Global predictions
    print("\n---- Global Metrics ----")
    print(f"Total factors evaluated: {total}")
    valid_prob_media = [p for p in prob_media_list if not np.isnan(p)]
    if valid_prob_media:
        print(f"Mean maximun references-class probability: {np.mean(valid_prob_media):.3f}")
    if entropy_list:
         print(f"Average Entropy: {np.mean(entropy_list):.3f}")
         print(f"Average Confidence Gap: {np.mean(confidence_gap_list):.3f}")
    if labeled_total:
        print(f"Overall top-1 match: {correct_binary}/{labeled_total}"
              f"({correct_binary / labeled_total:.1%})")
    if y_true:
        print(f"Single-class accuracy: {correct_strict}/{len(y_true)}"
              f"({correct_strict / len(y_true):.1%})")
    if new_labeled_total > 0:
        print(f"New-factor top-1 match: {new_correct}/{new_labeled_total}"
              f"({new_correct / new_labeled_total:.1%})")
    else:
        print("New factors without reference labels")
    if entropy_unique:
        print(f"Average Entropy (Unique factors): {np.mean(entropy_unique):.3f}")
        print(f"Average Confidence Gap (Unique factors): {np.mean(confidence_gap_unique):.3f}")
    if entropy_shared:
        print(f"Average Entropy (Shared factors): {np.mean(entropy_shared):.3f}")
        print(f"Average Confidence Gap (Shared factors): {np.mean(confidence_gap_shared):.3f}")

    if y_true:
        print("\nClassification Report (factors with single true class):")
        print(classification_report(y_true, y_pred, labels=list(range(len(cancer_types))), target_names=cancer_types, zero_division=0))
    else:
        print("\nNo factors with single true class for classification report.")

    # Store global metrics 
    metrics = {"Experiment": sheet_name,
               "Total factors evaluated": total,
               "Labeled factors": labeled_total,
               "Single-class factors": len(y_true),
               "New labeled factors": new_labeled_total,
               "Overall top-1 match": correct_binary/labeled_total if labeled_total else np.nan,
               "Single-class accuracy": correct_strict/len(y_true) if y_true else np.nan,
               "New-factor top-1 match": new_correct/new_labeled_total if new_labeled_total else np.nan,
               "Mean maximum reference-class probability": np.mean(valid_prob_media) if valid_prob_media else np.nan,
               "Average Entropy": np.mean(entropy_list) if entropy_list else np.nan,
               "Average Entropy (Unique factors)": np.mean(entropy_unique) if entropy_unique else np.nan,
               "Average Entropy (Shared factors)": np.mean(entropy_shared) if entropy_shared else np.nan,
               "Average Confidence Gap": np.mean(confidence_gap_list) if confidence_gap_list else np.nan,
               "Average Confidence Gap (Unique factors)": np.mean(confidence_gap_unique) if confidence_gap_unique else np.nan,
               "Average Confidence Gap (Shared factors)": np.mean(confidence_gap_shared) if confidence_gap_shared else np.nan}    

    # Save classification report
    if y_true:
        report = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=cancer_types, zero_division=0, output_dict=True)
        df_report = pd.DataFrame(report).transpose()
        df_report.to_csv(report_dir / f"{model_name}_{sheet_name}_Report.csv")       

    # Final prediction 
    individual_predictions = [prob['Prediction'] for prob in output.values()]
    pred_counts = Counter(individual_predictions)

    metrics["Global most predicted cancer type"] = (pred_counts.most_common(1)[0][0] if pred_counts else None)

    # Number of predictions per cancer subtype
    for cancer in cancer_types:
        metrics[f"Predicted {cancer}"] = pred_counts.get(cancer, 0)

    # Pie chart of predictions
    labels = [cancer for cancer in cancer_types if pred_counts.get(cancer, 0) > 0]
    values = [pred_counts[cancer] for cancer in labels]

    def absolute_counts(pct, all_vals):
        absolute = int(round(pct/100.*np.sum(all_vals)))
        return f"{absolute}"

    # Same colors for each pie figure 
    cancer_colors ={"Melanoma": plt.cm.Paired.colors[0],
                    "SCC": plt.cm.Paired.colors[1],
                    "BCC": plt.cm.Paired.colors[2]}
    if values:
        plt.figure(figsize = (8, 6))
        plt.pie(values, labels=labels, autopct= lambda pct: absolute_counts(pct, values), startangle=140, colors=[cancer_colors[c] for c in labels])
        plt.title(f"Distribution of prediction by cancer type\n"
                  f"{model_name} - {sheet_name}")
        plt.axis("equal")
        plt.savefig(pie_dir / f"{model_name}_{sheet_name}.png", dpi=300, bbox_inches="tight")
        plt.close()

    # Return experimen resuts 
    return metrics, df_results

# Automated prediction analysis
if __name__ == "__main__":
    excel_file = pd.ExcelFile(input_file)
    all_metrics = []
    all_results = {}

    # Expected experiment name
    expected_sheet = [f"{cancer}{rep}_{dist}" 
                      for cancer, distributions in [("Melanoma", "ABCD"), ("SCC", "ABCDE"), ("BCC", "ABCDE")]
                      for dist in distributions
                      for rep in range(1, 4)]
    # Verify that all experiments are avaliable
    missing_sheets = [sheet for sheet in expected_sheet if sheet not in excel_file.sheet_names]
    if missing_sheets:
        raise ValueError(f"Missing sheets: {missing_sheets}")
    output_file = save_dir / f"{model_name}_Predictive_Results.xlsx"
    
    #expected_sheet = ["Melanoma1_A"] para rueba

    # Run all experiments 
    for i, sheet_name in enumerate(expected_sheet, start=1):
        print("\n" + "=" * 60)
        print(f"Experiment {i}/{len(expected_sheet)}")
        print(f"Running: {model_name} - {sheet_name}")
        metrics, df_results = evaluate_experiment(sheet_name, excel_file)

        # Extract experimeny information
        match = re.fullmatch(r"(Melanoma|SCC|BCC)([1-3])_([A-E])", sheet_name)
        metrics["Cancer"] = match.group(1)
        metrics["Repetition"] = int(match.group(2))
        metrics["Distribution"] = match.group(3)

        all_metrics.append(metrics)
        all_results[sheet_name] = df_results

        # Create global metrics table
        df_global = pd.DataFrame(all_metrics)

        first_columns = ["Experiment", "Cancer", "Distribution", "Repetition"]

        remaining_columns = [c for c in df_global.columns if c not in first_columns]

        df_global = df_global[first_columns + remaining_columns]

        # Save results after every experiment
        with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
            df_global.to_excel(writer, sheet_name="Global_Metrics", index=False)

            for name, results in all_results.items():

                results.to_excel(writer, sheet_name=name, index=False)

        print(f"Completed: {sheet_name}")

    print("\nAll predictive experiments completed.")
    print(f"Results saved in: {save_dir}")

    # Summary across the three repetitions
    numeric_columns = [c for c in df_global.select_dtypes(include=np.number).columns if c != "Repetition"]

    df_summary = df_global.groupby(["Cancer", "Distribution"], sort=False)[numeric_columns].agg(["mean", "std"])

    df_summary.columns = [f"{metric}_{stat}" for metric, stat in df_summary.columns]

    df_summary = df_summary.reset_index()

    # Add statistical summary to the results workbook
    with pd.ExcelWriter(output_file, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:

        df_summary.to_excel(writer, sheet_name="Summary", index=False)

    print("Statistical summary saved.")    

# python iGAT_predict.py
# MAC conda activate models_keras3