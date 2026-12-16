import os
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

def run_clustering(file_path: str) -> None:
    try:
        if not os.path.exists(file_path):
            sys.stderr.write(f"Erreur : Le fichier source '{file_path}' est introuvable.\n")
            sys.exit(84)

        df = pd.read_csv(
            file_path, 
            header=None, 
            engine='python', 
            on_bad_lines='skip'
        )

        if df.shape[1] == 3:
            df.columns = ['id', 'color', 'text']
        elif df.shape[1] == 2:
            df.columns = ['id', 'text']
        else:
            df.rename(columns={df.columns[0]: 'id', df.columns[-1]: 'text'}, inplace=True)

        df['text'] = df['text'].fillna('')

        vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=1000
        )
        X = vectorizer.fit_transform(df['text'].astype(str))

        kmeans_model = KMeans(
            n_clusters=8,
            random_state=42,
            n_init=10
        )
        df['cluster'] = kmeans_model.fit_predict(X)

        output_dir = os.path.join('data', 'processed')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'clustered_patients.csv')

        cols_to_export = [col for col in ['id', 'cluster', 'color', 'text'] if col in df.columns]
        df[cols_to_export].to_csv(output_path, index=False)

        print(f"✔ Clustering exécuté avec succès. Fichier généré : {output_path}")
        sys.exit(0)

    except Exception as error:
        sys.stderr.write(f"Erreur lors du traitement du clustering : {str(error)}\n")
        sys.exit(84)

if __name__ == "__main__":
    default_input_path = os.path.join('data', 'raw', 'Student_Dataset.csv')
    input_path = sys.argv[1] if len(sys.argv) > 1 else default_input_path
    
    run_clustering(input_path)