import argparse
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
import joblib

class DemandModelPredictor:
    def __init__(self, categorical_cols, numeric_cols, emb_cols):
        self.categorical_cols = categorical_cols
        self.numeric_cols = numeric_cols
        self.emb_cols = emb_cols

    def parse_embedding(self, x):
        return np.array(list(map(float, x.split(','))))

    def preprocess_test(self, test_df):
        # Rellenar amb NOT_APPLICABLE
        test_df[self.categorical_cols] = test_df[self.categorical_cols].fillna("NOT_APPLICABLE")
        # Si hi ha valors nuls en numèrics, omplir amb la mediana
        for col in self.numeric_cols:
            test_df[col] = test_df[col].fillna(test_df[col].median())

        test_df['embedding_vec'] = test_df['image_embedding'].apply(self.parse_embedding)

        X_test = pd.concat([
            test_df[self.categorical_cols],
            test_df[self.numeric_cols],
            pd.DataFrame(np.stack(test_df['embedding_vec'].values), columns=self.emb_cols)
        ], axis=1)

        return X_test

    def load_models(self, cb_model_path, knn_model_path):
        self.cb_model = CatBoostRegressor()
        self.cb_model.load_model(cb_model_path)
        self.knn_model = joblib.load(knn_model_path)

    def predict(self, X_test):
        pred_cb = self.cb_model.predict(X_test.values)
        emb_test_only = X_test[self.emb_cols].values
        pred_knn = self.knn_model.predict(emb_test_only)
        final_pred = 0.8 * pred_cb + 0.2 * pred_knn
        final_pred_int = np.rint(np.clip(final_pred * 1.1, 0, None)).astype(int)
        return final_pred_int

def main(input_path, output_path):
    categorical_cols = [
        'aggregated_family','family','category','fabric','color_name',
        'length_type','silhouette_type','waist_type','neck_lapel_type',
        'sleeve_length_type','heel_shape_type','toecap_type',
        'woven_structure','knit_structure','print_type',
        'archetype','moment'
    ]

    numeric_cols = [
        'life_cycle_length','num_stores','num_sizes','price'
    ]

    test = pd.read_csv(input_path, sep=';')
    # Adjust emb_cols length to your embedding dimension (example here 512)
    emb_cols = [f"emb_{i}" for i in range(512)]

    predictor = DemandModelPredictor(categorical_cols, numeric_cols, emb_cols)
    predictor.load_models('catboost_model.cbm', 'knn_model.pkl')

    X_test = predictor.preprocess_test(test)
    predictions = predictor.predict(X_test)

    submission = pd.DataFrame({
        'ID': test['ID'],
        'Production': predictions
    })

    submission.to_csv(output_path, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict demand with pretrained models.")
    parser.add_argument('-i', '--input', required=True, help="Input test CSV filepath")
    parser.add_argument('-o', '--output', required=True, help="Output CSV filepath for predictions")
    args = parser.parse_args()

    main(args.input, args.output)
