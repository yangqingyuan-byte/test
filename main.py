import torch

import pandas as pd
import numpy as np
import random, argparse
import pickle
import os
from colorama import init, Fore

init(autoreset=True)

from evaluation.metrics import get_metrics
from model_wrapper import *
from HP_list import Optimal_Multi_algo_HP_dict


def set_seed(seed):
    # seeding
    seed = seed
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    print("CUDA Available: ", torch.cuda.is_available())
    print("cuDNN Version: ", torch.backends.cudnn.version())


if __name__ == '__main__':

    ## ArgumentParser
    basic_path = 'Datasets/TSB-AD-M'
    parser = argparse.ArgumentParser(description='Running MTS Anomaly Detection with IGAD')
    parser.add_argument('--dataset', type=str, default='SMD')
    parser.add_argument('--AD_Name', type=str, default='FITS')
    parser.add_argument('--IGN', action='store_true', default=False)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    # Load file
    with open(f'{basic_path}/{args.dataset}.pickle', 'rb') as file:
        dataset_files = pickle.load(file)
    file.close()
    dataset_files = sorted(dataset_files)
    dataset_files = [dataset_files[0]]

    # Create path for saving the final results
    results_save_path = f'Results/'
    os.makedirs(results_save_path, exist_ok=True)

    device = torch.device(args.device)
    seeds = [2024, 2025, 2026, 2027, 2028]

    # Record detailed results
    df_records = pd.DataFrame(
        columns=['AUC-PR', 'AUC-ROC', 'VUS-PR', 'VUS-ROC', 'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1',
                 'Affiliation-F', 'Seed'])

    if args.IGN:
        with open('OPTIMAL_IGAD_PARAMETERS.pkl', 'rb') as file:
            parameter_dict = pickle.load(file)
        file.close()
        idem_weight = parameter_dict[args.AD_Name][args.dataset]['idem_weight']
        tight_weight = parameter_dict[args.AD_Name][args.dataset]['tight_weight']
        alpha = parameter_dict[args.AD_Name][args.dataset]['alpha']

        for seed in seeds:
            set_seed(seed)
            for data_file in dataset_files:
                df = pd.read_csv(basic_path + '/' + data_file).dropna()
                data = df.iloc[:, 0:-1].values.astype(float)
                label = df['Label'].astype(int).to_numpy()

                slidingWindow = find_length_rank(data, rank=1)
                train_index = data_file.split('.')[0].split('_')[-3]
                data_train = data[:int(train_index), :]
                try:
                    Optimal_Det_HP = Optimal_Multi_algo_HP_dict[args.AD_Name]
                except:
                    Optimal_Det_HP = {}

                if args.AD_Name in Semisupervise_AD_Pool:
                    print(Fore.RED + f'run_Semisupervise_AD_with_IGAD: {args.AD_Name}')
                    output = run_Semisupervise_AD_with_IGAD(args.AD_Name, data_train, data, idem_weight, tight_weight,
                                                            alpha, device, **Optimal_Det_HP)
                elif args.AD_Name in Unsupervise_AD_Pool:
                    print(Fore.RED + f'run_Unsupervise_AD_with_IGAD: {args.AD_Name}')
                    output = run_Unsupervise_AD_with_IGAD(args.AD_Name, data, idem_weight, tight_weight, alpha, device,
                                                          **Optimal_Det_HP)
                else:
                    raise Exception(f"{args.AD_Name} is not defined")

                if isinstance(output, np.ndarray):
                    evaluation_result = get_metrics(output, label, slidingWindow=slidingWindow,
                                                    pred=output > (np.mean(output) + 3 * np.std(output)))
                    new_records = {
                        'AUC-PR': evaluation_result['AUC-PR'],
                        'AUC-ROC': evaluation_result['AUC-ROC'],
                        'VUS-PR': evaluation_result['VUS-PR'],
                        'VUS-ROC': evaluation_result['VUS-ROC'],
                        'Standard-F1': evaluation_result['Standard-F1'],
                        'PA-F1': evaluation_result['PA-F1'],
                        'Event-based-F1': evaluation_result['Event-based-F1'],
                        'R-based-F1': evaluation_result['R-based-F1'],
                        'Affiliation-F': evaluation_result['Affiliation-F'],
                        'Seed': seed
                    }
                    df_records = pd.concat([df_records, pd.DataFrame([new_records])], ignore_index=True)
                    print('Evaluation Result: ', evaluation_result)
                else:
                    print(f'At {args.filename}: ' + output)

        seed_means = df_records.groupby('Seed').mean()
        final_means = seed_means.mean()
        final_stds = seed_means.std()
        result_df = pd.DataFrame({
            'Metric': seed_means.columns,
            'Mean of Means': final_means.values,
            'Std of Means': final_stds.values
        })
        print(result_df)

    if not args.IGN:
        for seed in seeds:
            set_seed(seed)
            for data_file in dataset_files:
                df = pd.read_csv(basic_path + '/' + data_file).dropna()
                data = df.iloc[:, 0:-1].values.astype(float)
                label = df['Label'].astype(int).to_numpy()

                slidingWindow = find_length_rank(data, rank=1)
                train_index = data_file.split('.')[0].split('_')[-3]
                data_train = data[:int(train_index), :]
                try:
                    Optimal_Det_HP = Optimal_Multi_algo_HP_dict[args.AD_Name]
                except:
                    Optimal_Det_HP = {}

                if args.AD_Name in Semisupervise_AD_Pool:
                    print(Fore.BLUE + f'run_Semisupervise_AD: {args.AD_Name}')
                    output = run_Semisupervise_AD(args.AD_Name, data_train, data, **Optimal_Det_HP)
                elif args.AD_Name in Unsupervise_AD_Pool:
                    print(Fore.BLUE + f'run_Unsupervise_AD: {args.AD_Name}')
                    output = run_Unsupervise_AD(args.AD_Name, data, **Optimal_Det_HP)
                else:
                    raise Exception(f"{args.AD_Name} is not defined")

                if isinstance(output, np.ndarray):
                    evaluation_result = get_metrics(output, label, slidingWindow=slidingWindow,
                                                    pred=output > (np.mean(output) + 3 * np.std(output)))
                    new_records = {
                        'AUC-PR': evaluation_result['AUC-PR'],
                        'AUC-ROC': evaluation_result['AUC-ROC'],
                        'VUS-PR': evaluation_result['VUS-PR'],
                        'VUS-ROC': evaluation_result['VUS-ROC'],
                        'Standard-F1': evaluation_result['Standard-F1'],
                        'PA-F1': evaluation_result['PA-F1'],
                        'Event-based-F1': evaluation_result['Event-based-F1'],
                        'R-based-F1': evaluation_result['R-based-F1'],
                        'Affiliation-F': evaluation_result['Affiliation-F'],
                        'Seed': seed
                    }
                    df_records = pd.concat([df_records, pd.DataFrame([new_records])], ignore_index=True)
                    print('Evaluation Result: ', evaluation_result)
                else:
                    print(f'At {args.filename}: ' + output)

        seed_means = df_records.groupby('Seed').mean()
        final_means = seed_means.mean()
        final_stds = seed_means.std()
        result_df = pd.DataFrame({
            'Metric': seed_means.columns,
            'Mean of Means': final_means.values,
            'Std of Means': final_stds.values
        })
        print(result_df)
