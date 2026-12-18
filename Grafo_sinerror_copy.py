import pandas as pd
import networkx as nx
import math
import numpy as np
from pathlib import Path 

# This function ensures that node names are clean and consistent
def clean_node_name(n):
    if isinstance(n, set):
        return list(n)[0]
    if isinstance(n, float)and np.isnan(n):
        return None
    return str(n).strip()

def multicancer_graph2():
    # Rute to the Excel file
    Project_dir = Path(__file__).parent
    archivo_excel = Project_dir / "data" / "Factors_risks.xlsx" 
    # Dictionary to map each cancer type to its corresponding sheet name in the Excel file
    type_cancer_sheets = {
        "Melanoma": {"Factores": "Melanoma", "Interaction": "Interaction_m"},
        "SCC": {"Factores": "SCC", "Interaction": "Interaction_scc"},
        "BCC": {"Factores": "BCC", "Interaction": "Interaction_bcc"}
    }
    # Create an undirected graph
    G = nx.Graph() 

    # Inicial pocition for the central nodes
    x_base = -3000
    espacio = 3000

    # Color map for different node types
    color_map = {
        "cancer": "red",
        "gen": "lightblue",
        "metabolite": "orange",
        "microbiota": "lightgreen",
        "miRNA": "yellow",
        "meta": "gray"
    }

    # Process each cancer type
    def process_cancer_type(cancer_type, factor_sheet, interaction_sheet, x_pos):
    
        # Define central node
        G.add_node(cancer_type, tipo="cancer") # Add a central node representing the cancer type
        G.nodes[cancer_type]['X Location'] = x_pos
        G.nodes[cancer_type]['Y Location'] = 0

        # Read factors 
        df_f = pd.read_excel(archivo_excel, sheet_name=factor_sheet)
        genes = [clean_node_name(g) for g in df_f["GEN/PROTEIN"].dropna() if clean_node_name(g)]
        metabolites = [clean_node_name(m) for m in df_f["Metabolites"].dropna() if clean_node_name(m)]
        microbiota = [clean_node_name(mb) for mb in df_f["Microbiota"].dropna() if clean_node_name(mb)]
        miRNA = [clean_node_name(mr) for mr in df_f["has-miRNA"].dropna() if clean_node_name(mr)]

        # Add nodes to the graph with their respective types    
        nodes = [(g, 'gen') for g in genes] + \
                [(m, 'metabolite') for m in metabolites] + \
                [(mb, 'microbiota') for mb in microbiota] + \
                [(mr, 'miRNA') for mr in miRNA]

         #Add nodes and connect to central node
        for node, tipo in nodes:
            if node not in G.nodes:
                G.add_node(node, tipo=tipo)
            G.add_edge(cancer_type, node) 

        # Read interactions
        df_int = pd.read_excel(archivo_excel, sheet_name=interaction_sheet)
        for _, row in df_int.iterrows():
            src, trt = row["Source"], row["Target"]
            if src in G.nodes and trt in G.nodes:
                G.add_edge(src, trt, relation=row.get("Type_relation", "unknow"))  # Add edge between interacting nodes

        # Distrubute nodes around the central node in a circular layout
        neighbors = [n for n in G.neighbors(cancer_type) if n != cancer_type]
        num_neighbors = len(neighbors)
        radius = 3000 + (num_neighbors * 50)  # Adjust radius based on number of neighbors
        for i, node in enumerate(neighbors):
            angle = 2 * math.pi * i / num_neighbors
            x = x_pos + radius * math.cos(angle)
            y = radius * math.sin(angle)
            G.nodes[node]['X Location'] = float(x)
            G.nodes[node]['Y Location'] = float(y)

    # Process each cancer type and position them
    for i, (cancer_type, sheets) in enumerate(type_cancer_sheets.items()):
        x_pos = x_base + i * espacio
        process_cancer_type(cancer_type, sheets["Factores"], sheets["Interaction"], x_pos)
    
    # Assign colors to nodes based on their type
    for n, data in G.nodes(data=True):
        data['color'] = color_map.get(data['tipo'], 'gray')  # Default to gray if type is unknown
        data['size'] = 120 if data['tipo'] == 'cancer' else 40  # Larger size for cancer nodes


    # Add meta nodes for each type of factor
    meta_nodes = {
        "GENE_HUB": "gen",
        "METABOLITE_HUB": "metabolite",
        "MICROBIOTA_HUB": "microbiota",
        "MIRNA_HUB": "miRNA"
    }

    for hub, tipo in meta_nodes.items():
        if hub not in G:
            G.add_node(hub, tipo="meta")
            G.nodes[hub]['color'] = 'gray'
            G.nodes[hub]['size'] = 80

            for cancer in ["Melanoma", "SCC", "BCC"]:
                if cancer in G:
                    G.add_edge(cancer, hub)

    print("\nSummary of connections by central node:")
    for cancer_type in type_cancer_sheets.keys():
        neigh = list(G.neighbors(cancer_type))
        print(f"- {cancer_type}: {len(neigh)} connected nodes")
    
    print("\n🔍 Checking for specified interactions in Excel:") 
    for cancer_type, sheets in type_cancer_sheets.items():
        df_int = pd.read_excel(archivo_excel, sheet_name=sheets["Interaction"])
        total_interactions = len(df_int)
        missing_interactions = []

        for _, row in df_int.iterrows():
            src, trt = row["Source"], row["Target"]
            # Check if both nodes exist and if the edge is in the graph
            if not (G.has_node(src) and G.has_node(trt) and G.has_edge(src, trt)):
                missing_interactions.append((src, trt))

        print(f"\n🧬 {cancer_type}:")
        print(f" - Total stipulated in Excel: {total_interactions}")
        print(f" - Interactions found in the graph: {total_interactions - len(missing_interactions)}")
        print(f" - Missing interactions: {len(missing_interactions)}")

        if missing_interactions:
            print(" ⚠️ Interactions not found:")
            for src, trt in missing_interactions:
                print(f"   - {src} ↔ {trt}")

        else:
            print(" ✅ All interactions are correctly represented.")

    return G

if __name__ == "__main__":
    G = multicancer_graph2()
    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())
    
# Aseguramos que todos los nodos y aristas tengan atributos
# for n, data in G.nodes(data=True):
#     if "tipo" not in data:
#         G.nodes[n]["tipo"] = "desconocido"

# for u, v, data in G.edges(data=True):
#     if "relation" not in data:
#         G.edges[u, v]["relation"] = "asociado"

# nx.write_graphml(G, "Network_final_review.graphml")
# print("✅ Archivo 'Network_final_review.graphml' exportado correctamente.")



