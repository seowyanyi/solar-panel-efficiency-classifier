default_config = {
    'data_path': '../data/weather.db',
    'data_table_name': 'weather',
    'test_size': 0.2,
    'random_state': 42,
    'models': {
        'logistic_regression': {
            'multi_class': 'multinomial',
            'solver': 'lbfgs',
            'max_iter': 1000
        },
        'random_forest': {
            'n_estimators': 100, 
            'max_depth': 10
        },
        'svm': {
            'kernel': 'rbf',
            'C': 1.0,
            'gamma': 'scale'
        }
    },    
    'target_column': 'Daily Solar Panel Efficiency'
}