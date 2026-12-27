import os
import torch
import torch.nn.functional as F


class FlowCubeEncoder:
    def __init__(self, K, device='cpu', temp=1.0, noise_mode='hard', eps=1e-6,
                 init_mode='quasi', seed=None, save_path=None, save=True,
                 metadata=None, codebook_path=None, **kwargs):
        self.K = K
        self.device = device
        self.temp = temp
        self.noise_mode = noise_mode
        self.eps = eps
        self.init_mode = 'external' if codebook_path else init_mode
        self.seed = None if codebook_path else seed
        self.save_path = save_path
        self.save = save
        self.metadata = metadata or {}
        self.codebook_path = codebook_path

        self.codebook = self._init_codebook(K).to(device)

        dists = torch.cdist(self.codebook, self.codebook)
        dists.diagonal().fill_(float('inf'))
        self.min_dist = dists.min().item()

    def _canonical_seed(self):
        return None if self.seed is None else int(self.seed)

    def _expected_metadata(self, K):
        metadata = dict(self.metadata)
        metadata.update(
            K=int(K),
            init_mode=self.init_mode,
            seed=self._canonical_seed(),
        )
        return metadata

    def _validate_codebook(self, points, K):
        if not isinstance(points, torch.Tensor):
            raise TypeError(f"Cube codebook must be a tensor, got {type(points)}")
        if tuple(points.shape) != (int(K), 3):
            raise ValueError(
                f"Cube codebook shape mismatch: expected {(int(K), 3)}, got {tuple(points.shape)}"
            )
        if not torch.is_floating_point(points):
            raise TypeError(f"Cube codebook must be floating point, got {points.dtype}")
        if not torch.isfinite(points).all():
            raise ValueError("Cube codebook contains non-finite values")
        if torch.unique(points, dim=0).shape[0] != int(K):
            raise ValueError("Cube codebook contains duplicate points")
        return points.detach().to(dtype=torch.float32).contiguous()

    def _load_external_codebook(self, K):
        if not os.path.isfile(self.codebook_path):
            raise FileNotFoundError(f"External cube codebook does not exist: {self.codebook_path}")
        obj = torch.load(self.codebook_path, map_location='cpu')
        if isinstance(obj, torch.Tensor):
            return self._validate_codebook(obj, K)
        if not isinstance(obj, dict) or 'codebook' not in obj:
            raise ValueError(f"Invalid external cube codebook file: {self.codebook_path}")
        expected = dict(self.metadata, K=int(K))
        for key, value in expected.items():
            if key in obj and obj[key] != value:
                raise ValueError(
                    f"External cube codebook metadata mismatch for {key}: "
                    f"expected {value}, got {obj[key]}"
                )
        return self._validate_codebook(obj['codebook'], K)

    def _load_codebook(self, K):
        obj = torch.load(self.save_path, map_location='cpu')
        if isinstance(obj, torch.Tensor):
            return self._validate_codebook(obj, K)

        if not isinstance(obj, dict) or 'codebook' not in obj:
            raise ValueError(f"Invalid cube codebook file: {self.save_path}")

        expected = self._expected_metadata(K)
        for key, value in expected.items():
            saved = obj.get(key)
            if key in ['K', 'seed'] and saved is not None:
                saved = int(saved)
            if saved != value:
                raise ValueError(
                    f"Cube codebook metadata mismatch for {key}: expected {value}, got {saved}. "
                    f"Remove {self.save_path} or use a different env.o."
                )
        return self._validate_codebook(obj['codebook'], K)

    def _save_codebook(self, points, K):
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        payload = dict(self._expected_metadata(K), codebook=points.cpu())
        tmp_path = f"{self.save_path}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, self.save_path)

    def _init_codebook(self, K):
        external = self._load_external_codebook(K) if self.codebook_path else None
        if self.save_path is not None and os.path.exists(self.save_path):
            persisted = self._load_codebook(K)
            if external is not None and not torch.equal(persisted, external):
                raise ValueError(
                    f"External cube codebook {self.codebook_path} does not match "
                    f"the persisted codebook at {self.save_path}; use a different env.o."
                )
            return persisted

        if self.save_path is not None and not self.save:
            raise FileNotFoundError(
                f"Cube codebook does not exist at {self.save_path}; main process should create it first."
            )

        if external is not None:
            points = external
        elif self.init_mode == 'quasi':
            points = self._init_cube_volume(K)
        elif self.init_mode == 'random':
            points = self._init_random(K)
        else:
            raise NotImplementedError(f"Unknown cube init_mode: {self.init_mode}")

        if self.save_path is not None and self.save:
            self._save_codebook(points, K)
        return points

    def _init_random(self, K):
        if self.seed is None:
            raise ValueError("FlowCubeEncoder init_mode='random' requires `seed`")
        gen = torch.Generator(device='cpu').manual_seed(int(self.seed))
        return torch.rand((K, 3), generator=gen, dtype=torch.float32) * 2.0 - 1.0

    def _init_cube_volume(self, K):

        increments = torch.tensor([2**0.5, 3**0.5, 5**0.5])
        
        indices = torch.arange(K, dtype=torch.float32).view(-1, 1)

        points = (indices * increments) % 1.0

        p_min = points.min(dim=0, keepdim=True)[0]
        p_max = points.max(dim=0, keepdim=True)[0]
        points = (points - p_min) / (p_max - p_min + 1e-7)
        
        return points * 2.0 - 1.0

    def encode(self, mask, noise_scale=0.2, **kwargs):

        if mask.dtype == torch.long:
            base = self.codebook[mask]
        else:
            base = torch.matmul(mask, self.codebook)

        if noise_scale > 0:
            dist_scale = noise_scale * self.min_dist
            
            if self.noise_mode == 'hard':
                noise = (torch.rand_like(base) * 2 - 1) * dist_scale
            else:
                noise = torch.randn_like(base) * dist_scale
                
            base = base + noise
            
        return base

    def get_logits(self, x):

        B, H, W, C = x.shape
        x_flat = x.view(-1, C)

        dists = torch.cdist(x_flat, self.codebook)
        
        logits = -dists / self.temp
        return logits.view(B, H, W, self.K)

    def decode(self, x):
        return torch.argmax(self.get_logits(x), dim=-1)
    
    def get_dist_square(self, x):

        B, H, W, _ = x.shape
        x_flat = x.view(-1, 3) 

        x_sq = torch.sum(x_flat**2, dim=1, keepdim=True)
        c_sq = torch.sum(self.codebook**2, dim=1, keepdim=True).T
        cross = torch.matmul(x_flat, self.codebook.T)
        dists_sq = (x_sq + c_sq - 2 * cross).clamp_min(0.0)

        return dists_sq.view(B, H, W, self.K)

    