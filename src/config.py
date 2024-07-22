default_config = {
    'data_path': '../data/weather.db',
    'data_table_name': 'weather',
    'test_size': 0.2,
    'random_state': 42,
    'models': {
        'logistic_regression': {
            'solver': 'lbfgs',
            'max_iter': 1000,
            'class_weight': 'balanced'
        },
        'random_forest': {
            'n_estimators': 50, 
            'max_depth': 10,
            'class_weight': 'balanced'
        },
        'svm': {
            'kernel': 'linear',
            'C': 1.0,
            'gamma': 'scale',
            'class_weight': 'balanced'
        }
    },    
    'target_column': 'daily_solar_efficiency_encoded'
}