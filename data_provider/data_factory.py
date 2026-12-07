from data_provider.dataset_radar_journal import Dataset_RadarJournal
from data_provider.dataset_ipix import Dataset_IPIX
from torch.utils.data import DataLoader

data_dict = {
    # 'ETTh1': Dataset_ETT_hour,
    # 'ETTh2': Dataset_ETT_hour,
    # 'ETTm1': Dataset_ETT_minute,
    # 'ETTm2': Dataset_ETT_minute,
    # 'ECL': Dataset_Custom,
    # 'Traffic': Dataset_Custom,
    # 'Weather': Dataset_Custom,
    'RadarJournal': Dataset_RadarJournal,
    'IPIX': Dataset_IPIX,
    # 'm4': Dataset_M4,
}


def data_provider(args, flag):
    Data = data_dict.get(args.data)
    if Data is None:
        supported = ", ".join(sorted(data_dict.keys()))
        raise ValueError(
            f"Unsupported dataset '{args.data}'. Add a loader mapping in data_provider/data_factory.py. "
            f"Supported datasets: {supported}"
        )

    timeenc = 0 if args.embed != 'timeF' else 1
    percent = args.percent

    if flag in ['val', 'test']:
        shuffle_flag = False
        drop_last = False
        batch_size = getattr(args, 'eval_batch_size', args.batch_size)
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    if args.data == 'm4':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )
    elif args.data == 'RadarJournal':
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=bool(getattr(args, 'scale', 1)),
            timeenc=timeenc,
            freq=freq,
            percent=percent,
            seasonal_patterns=args.seasonal_patterns,
            radar_journal_feature_set=getattr(args, 'radar_journal_feature_set', 'iq_history'),
            radar_journal_train_ratio=getattr(args, 'radar_journal_train_ratio', 0.7),
            radar_journal_val_ratio=getattr(args, 'radar_journal_val_ratio', 0.15),
            radar_journal_sequence_mode=getattr(args, 'radar_journal_sequence_mode', 'range_bin'),
            radar_journal_split_mode=getattr(args, 'radar_journal_split_mode', 'time'),
            radar_journal_split_seed=getattr(args, 'radar_journal_split_seed', 2026),
            radar_journal_split_context=getattr(args, 'radar_journal_split_context', 'independent'),
            radar_journal_roll_window=getattr(args, 'radar_journal_roll_window', 16),
            radar_journal_lag_list=getattr(args, 'radar_journal_lag_list', '1,2,3,5,10,20'),
            radar_journal_range_bins=getattr(args, 'radar_journal_range_bins', ''),
            radar_journal_sea_states=getattr(args, 'radar_journal_sea_states', ''),
            radar_journal_exclude_sea_states=getattr(args, 'radar_journal_exclude_sea_states', ''),
            radar_journal_source_files=getattr(args, 'radar_journal_source_files', ''),
            radar_journal_exclude_source_files=getattr(args, 'radar_journal_exclude_source_files', ''),
            radar_journal_recursive_data=getattr(args, 'radar_journal_recursive_data', 0),
            clutter_only=getattr(args, 'clutter_only', 0),
            scaler_type=getattr(args, 'scaler_type', 'standard'),
            train_stride=getattr(args, 'train_stride', 1),
            output_dim=getattr(args, 'c_out', None),
            predict_stride=getattr(args, 'predict_stride', 1),
            shared_scaler_state=getattr(args, 'shared_scaler_state', None),
        )
    elif args.data == 'IPIX':
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=bool(getattr(args, 'scale', 1)),
            timeenc=timeenc,
            freq=freq,
            percent=percent,
            seasonal_patterns=args.seasonal_patterns,
            ipix_feature_set=getattr(args, 'ipix_feature_set', 'iq_history'),
            ipix_train_ratio=getattr(args, 'ipix_train_ratio', 0.7),
            ipix_val_ratio=getattr(args, 'ipix_val_ratio', 0.15),
            ipix_sequence_mode=getattr(args, 'ipix_sequence_mode', 'range_bin'),
            ipix_split_mode=getattr(args, 'ipix_split_mode', 'time'),
            ipix_split_seed=getattr(args, 'ipix_split_seed', 2026),
            ipix_split_context=getattr(args, 'ipix_split_context', 'independent'),
            ipix_roll_window=getattr(args, 'ipix_roll_window', 16),
            ipix_lag_list=getattr(args, 'ipix_lag_list', '1,2,3,5,10,20'),
            ipix_range_bins=getattr(args, 'ipix_range_bins', ''),
            scaler_type=getattr(args, 'scaler_type', 'standard'),
            train_stride=getattr(args, 'train_stride', 1),
            output_dim=getattr(args, 'c_out', None),
            predict_stride=getattr(args, 'predict_stride', 1),
            shared_scaler_state=getattr(args, 'shared_scaler_state', None),
        )
    else:
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=bool(getattr(args, 'scale', 1)),
            timeenc=timeenc,
            freq=freq,
            percent=percent,
            seasonal_patterns=args.seasonal_patterns
        )

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
