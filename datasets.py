from torch.utils.data import Dataset

class ShakespeareDataset(Dataset):
    """
    Dataset for Shakespeare text
    Each sample is a block of text of length block_size
    """
    def __init__(self, data, block_size):
        """
        Args:
            data (torch.Tensor): Tensor of character indices
            block_size (int): Length of each sample
        """
        self.data = data
        self.block_size = block_size

    def __len__(self):
        """
        Returns:
            int: Number of samples
        """
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        """
        Args:
            idx (int): Index of sample
        Returns:
            tuple: (x, y) where x is the input and y is the target
        """
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + 1 + self.block_size]
        return x, y