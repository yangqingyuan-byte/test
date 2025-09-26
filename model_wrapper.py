from sklearn.preprocessing import MinMaxScaler
from models.utils.slidingWindows import find_length_rank

Unsupervise_AD_Pool = ['SR', 'NORMA', 'Series2Graph', 'Sub_IForest', 'IForest', 'LOF', 'Sub_LOF', 'POLY', 'MatrixProfile', 'Sub_PCA', 'PCA', 'HBOS', 
                        'Sub_HBOS', 'KNN', 'Sub_KNN','KMeansAD', 'KMeansAD_U', 'KShapeAD', 'COPOD', 'CBLOF', 'COF', 'EIF', 'RobustPCA', 'Lag_Llama', 'TimesFM', 'Chronos', 'MOMENT_ZS']
Semisupervise_AD_Pool = ['SAND', 'MCD', 'Sub_MCD', 'OCSVM', 'Sub_OCSVM', 'AutoEncoder', 'CNN', 'LSTMAD', 'TranAD', 'USAD', 'OmniAnomaly', 
                        'AnomalyTransformer', 'TimesNet', 'FITS', 'Donut', 'OFA', 'MOMENT_FT', 'DAGMM', 'MSCRED', 'CAE_M', 'MTAD_GAT', 'MAD_GAN', 'MEMTO', 'FGANomaly', 'LSTM_AE', 'PerimidFormer', 'ModernTCN', 'SARAD', 'ACAE']

def run_Unsupervise_AD(model_name, data, **kwargs):
    try:
        function_name = f'run_{model_name}'
        function_to_call = globals()[function_name]
        results = function_to_call(data, **kwargs)
        return results
    except:
        error_message = f"Model function '{function_name}' is not defined."
        print(error_message)
        return error_message


def run_Semisupervise_AD(model_name, data_train, data_test, **kwargs):
    try:
        function_name = f'run_{model_name}'
        function_to_call = globals()[function_name]
        results = function_to_call(data_train, data_test, **kwargs)
        return results
    except Exception as e:
        error_message = f"Model function '{function_name}' is not defined."
        print(e)
        print(error_message)
        return error_message


"""
    Here are the relative functions for running IGAD for MTS anomaly detection.
"""
# Additional functions for IGAD
def run_Unsupervise_AD_with_IGAD(model_name, data, idem_weight, tight_weight, alpha, device, **kwargs):
    try:
        function_name = f'run_{model_name}_IGAD'
        function_to_call = globals()[function_name]
        results = function_to_call(data, idem_weight, tight_weight, alpha, device, **kwargs)
        return results
    except:
        error_message = f"Model function '{function_name}' is not defined."
        print(error_message)
        return error_message


# Additional functions for IGAD
def run_Semisupervise_AD_with_IGAD(model_name, data_train, data_test, idem_weight, tight_weight, alpha, device, **kwargs):
    try:
        function_name = f'run_{model_name}_IGAD'
        function_to_call = globals()[function_name]
        results = function_to_call(data_train, data_test, idem_weight, tight_weight, alpha, device, **kwargs)
        return results
    except Exception as e:
        error_message = f"Model function '{function_name}' is not defined."
        print(e)
        print(error_message)
        return error_message


# OmniAnomaly with IGAD
def run_OmniAnomaly_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=100, lr=0.002):
    from models.OmniAnomaly_IGAD import OmniAnomaly
    clf = OmniAnomaly(win_size=win_size, feats=data_test.shape[1], lr=lr, idem_weight=idem_weight,
                      tight_weight=tight_weight, alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


# AnomalyTransformer with IGAD
def run_AnomalyTransformer_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=100, lr=1e-4, batch_size=128):
    from models.AnomalyTransformer_IGAD import AnomalyTransformer
    clf = AnomalyTransformer(win_size=win_size, input_c=data_test.shape[1], output_c=data_test.shape[1], lr=lr,
                             batch_size=batch_size, idem_weight=idem_weight, tight_weight=tight_weight, alpha=alpha,
                             device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


# FITS with IGAD
def run_FITS_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=100, lr=1e-3):
    from models.FITS_IGAD import FITS
    clf = FITS(win_size=win_size, input_c=data_test.shape[1], lr=lr, batch_size=128, idem_weight=idem_weight,
               tight_weight=tight_weight, alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


# OFA with IGAD
def run_OFA_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=100, batch_size = 64):
    from models.OFA_IGAD import OFA
    clf = OFA(win_size=win_size, enc_in=data_test.shape[1], epochs=10, batch_size=batch_size, idem_weight=idem_weight,
              tight_weight=tight_weight, alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


# TimesNet with IGAD
def run_TimesNet_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=96, lr=1e-4):
    from models.TimesNet_IGAD import TimesNet
    clf = TimesNet(win_size=win_size, enc_in=data_test.shape[1], lr=lr, epochs=50, idem_weight=idem_weight,
                   tight_weight=tight_weight, alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


"""
    Models introduced externally
"""
def run_DAGMM(data_train, data_test, win_size=50, lr=0.001):
    from models.DAGMM import DAGMM
    clf = DAGMM(window=win_size, feature=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_DAGMM_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=50, lr=0.001):
    from models.DAGMM_IGAD import DAGMM
    clf = DAGMM(window=win_size, feature=data_test.shape[1], lr=lr, idem_weight=idem_weight, tight_weight=tight_weight,
                alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_MSCRED(data_train, data_test, win_size=50, lr=0.001):
    from models.MSCRED import MSCRED
    clf = MSCRED(window=win_size, feature=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_MSCRED_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=50, lr=0.001):
    from models.MSCRED_IGAD import MSCRED
    clf = MSCRED(window=win_size, feature=data_test.shape[1], lr=lr, idem_weight=idem_weight, tight_weight=tight_weight,
                 alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_CAE_M(data_train, data_test, win_size=50, lr=0.001):
    from models.CAE_M import CAE_M
    clf = CAE_M(window=win_size, feature=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_CAE_M_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=50, lr=0.001):
    from models.CAE_M_IGAD import CAE_M
    clf = CAE_M(window=win_size, feature=data_test.shape[1], lr=lr, idem_weight=idem_weight, tight_weight=tight_weight,
                alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_MTAD_GAT(data_train, data_test, win_size=50, lr=0.001):
    from models.MTAD_GAT import MTAD_GAT
    clf = MTAD_GAT(window=win_size, feature=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_MTAD_GAT_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=50, lr=0.001):
    from models.MTAD_GAT_IGAD import MTAD_GAT
    clf = MTAD_GAT(window=win_size, feature=data_test.shape[1], lr=lr, idem_weight=idem_weight, tight_weight=tight_weight,
                   alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_FGANomaly(data_train, data_test, win_size=50, lr=0.001):
    from models.FGANomaly import FGANomaly
    clf = FGANomaly(window=win_size, feature=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_FGANomaly_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=50, lr=0.001):
    from models.FGANomaly_IGAD import FGANomaly
    clf = FGANomaly(window=win_size, feature=data_test.shape[1], lr=lr, idem_weight=idem_weight, tight_weight=tight_weight,
                    alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_PerimidFormer(data_train, data_test, win_size=100, lr=1e-4):
    from models.PerimidFormer import PerimidFormer
    clf = PerimidFormer(window=win_size, feature=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_PerimidFormer_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=100, lr=1e-4):
    from models.PerimidFormer_IGAD import PerimidFormer
    clf = PerimidFormer(window=win_size, feature=data_test.shape[1], lr=lr, idem_weight=idem_weight,
                        tight_weight=tight_weight, alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_ModernTCN(data_train, data_test, win_size=100, lr=1e-4):
    from models.ModernTCN import ModernTCN
    clf = ModernTCN(window=win_size, feature=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_ModernTCN_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=100, lr=1e-4):
    from models.ModernTCN_IGAD import ModernTCN
    clf = ModernTCN(window=win_size, feature=data_test.shape[1], lr=lr, idem_weight=idem_weight,
                        tight_weight=tight_weight, alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_SARAD(data_train, data_test, win_size=100, lr=1e-4):
    from models.SARAD import SARAD
    clf = SARAD(window=win_size, feature=data_test.shape[1])
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_SARAD_IGAD(data_train, data_test, idem_weight, tight_weight, alpha, device, win_size=100, lr=1e-4):
    from models.SARAD_IGAD import SARAD
    clf = SARAD(window=win_size, feature=data_test.shape[1], idem_weight=idem_weight, tight_weight=tight_weight,
                alpha=alpha, device=device)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_AnomalyTransformer(data_train, data_test, win_size=100, lr=1e-4, batch_size=128):
    from models.AnomalyTransformer import AnomalyTransformer
    clf = AnomalyTransformer(win_size=win_size, input_c=data_test.shape[1], output_c=data_test.shape[1], lr=lr, batch_size=batch_size)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score

def run_OmniAnomaly(data_train, data_test, win_size=100, lr=0.002):
    from models.OmniAnomaly import OmniAnomaly
    clf = OmniAnomaly(win_size=win_size, feats=data_test.shape[1], lr=lr)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score


def run_TimesNet(data_train, data_test, win_size=96, lr=1e-4):
    from models.TimesNet import TimesNet
    clf = TimesNet(win_size=win_size, enc_in=data_test.shape[1], lr=lr, epochs=50)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score

def run_FITS(data_train, data_test, win_size=100, lr=1e-3):
    from models.FITS import FITS
    clf = FITS(win_size=win_size, input_c=data_test.shape[1], lr=lr, batch_size=128)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score

def run_OFA(data_train, data_test, win_size=100, batch_size = 64):
    from models.OFA import OFA
    clf = OFA(win_size=win_size, enc_in=data_test.shape[1], epochs=10, batch_size=batch_size)
    clf.fit(data_train)
    score = clf.decision_function(data_test)
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    return score
