import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.neighbors import KNeighborsRegressor
import joblib

class DemandModelTrainer:
    def __init__(self, categorical_cols, numeric_cols):
        self.categorical_cols = categorical_cols
        self.numeric_cols = numeric_cols
        self.emb_cols = None
        self.cat_features_idx = []

    def parse_embedding(self, x):
        return np.array(list(map(float, x.split(','))))

    def preprocess(self, train_df, test_df=None):
        # Rellenar amb NOT_APPLICABLE
        train_df[self.categorical_cols] = train_df[self.categorical_cols].fillna("NOT_APPLICABLE")
        if test_df is not None:
            test_df[self.categorical_cols] = test_df[self.categorical_cols].fillna("NOT_APPLICABLE")
        # Si hi ha valors nuls en numèrics, omplir amb la mediana
        for col in self.numeric_cols:
            train_df[col] = train_df[col].fillna(train_df[col].median())
            if test_df is not None:
                test_df[col] = test_df[col].fillna(train_df[col].median())

        # Embedding parsing per al model
        train_df['embedding_vec'] = train_df['image_embedding'].apply(self.parse_embedding)
        if test_df is not None:
            test_df['embedding_vec'] = test_df['image_embedding'].apply(self.parse_embedding)

        # Agrupem per ID per obtenir la demanda total i les característiques del producte
        agg = train_df.groupby('ID')['weekly_demand'].sum().reset_index().rename(columns={'weekly_demand': 'total_demand'})
        attrs = train_df.groupby('ID').first().reset_index()
        train_final = agg.merge(attrs, on='ID')

        emb_mat = np.stack(train_final['embedding_vec'].values)
        self.emb_cols = [f"emb_{i}" for i in range(emb_mat.shape[1])]
        emb_df = pd.DataFrame(emb_mat, columns=self.emb_cols)

        # Combinem totes les característiques: categoriques, numèriques i embeddings
        df_model = pd.concat([
            train_final[self.categorical_cols],
            train_final[self.numeric_cols],
            emb_df
        ], axis=1)

        y = train_final['total_demand'].values

        # Guardem índexs cat_features per CatBoost
        self.cat_features_idx = [df_model.columns.get_loc(c) for c in self.categorical_cols]

        return df_model, y

    def train_and_save(self, train_path):
        train = pd.read_csv(train_path, sep=';')

        df_model, y = self.preprocess(train)

        model = CatBoostRegressor(
            iterations=2500,
            depth=8,
            learning_rate=0.03,
            loss_function='RMSE',
            random_seed=42,
            verbose=200
        )
        model.fit(df_model.values, y, cat_features=self.cat_features_idx)

        emb_mat = np.stack(train.groupby('ID')['embedding_vec'].first().reset_index()['embedding_vec'].values)
        knn = KNeighborsRegressor(n_neighbors=5, metric='cosine')
        knn.fit(emb_mat, y)

        model.save_model('catboost_model.cbm')
        joblib.dump(knn, 'knn_model.pkl')

if __name__ == "__main__":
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

    trainer = DemandModelTrainer(categorical_cols, numeric_cols)
    trainer.train_and_save('train.csv')  # Adjust path to your train file
