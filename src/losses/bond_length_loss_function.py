from itertools import combinations
import numpy as np
import pandas as pd
import gemmi
import torch
from torch.utils.checkpoint import checkpoint

from .abstract_loss_funciton import AbstractLossFunction
from biotite.structure import connect_via_residue_names

class BondLengthLossFunction(AbstractLossFunction):
    def __init__(self, atom_array_object, device, collision_chunk_size=64, include_collision=True):
        self._device = device
        self._atom_array_object = atom_array_object
        self._collision_chunk_size = int(collision_chunk_size)
        self.include_collision = include_collision
        
        if self._collision_chunk_size < 1:
            raise ValueError("collision_chunk_size must be positive.")
        
        self._bonds, self._bond_lengths = self._initialize_topolgy_bonds()
        
        # store one radius per atom instead of an atom-by-atom matrix
        radii = np.array([gemmi.Element(atom.element).covalent_r
                          for atom in atom_array_object])
        self._atom_covalent_r = torch.as_tensor(radii, device=device)
        
        self._last_bond_length_loss = None
        self._last_collision_loss = None

    def _initialize_topolgy_bonds(self):
        topology = self._atom_array_object.bonds
        
        if topology is None:
            raise ValueError(
                "Bond-length loss requires the model's bond topology."
                )
        
        bonds = topology.as_array()
        
        if len(bonds):
            bonded_atoms = np.asarray(bonds[:, :2], dtype=np.int64)
        else:
            bonded_atoms = np.empty((0, 2), dtype=np.int64)
        
        bond_lengths = []
        for index_1, index_2 in bonded_atoms:
            element_1 = gemmi.Element(self._atom_array_object[index_1].element)
            element_2 = gemmi.Element(self._atom_array_object[index_2].element)
            bond_lengths.append(element_1.covalent_r + element_2.covalent_r)
        
        return (
            torch.as_tensor(bonded_atoms, device=self._device, dtype=torch.long,), 
            torch.as_tensor(bond_lengths, device=self._device, dtype=torch.float32,), 
                )
    
    def _initialize_collision_distances(self):
        atom_covalent_r = np.array([gemmi.Element(self._atom_array_object[index].element).covalent_r for index in range(len(self._atom_array_object))])
        atom_covalent_r = torch.tensor(atom_covalent_r, device=self._device)
        return (atom_covalent_r[None] + atom_covalent_r[:, None])
    
    def bond_length_loss(self, atom_locations, threshold=0.2 , l=2):
        bond_lengths = (atom_locations[:, self._bonds[:, 0]] - atom_locations[:, self._bonds[:, 1]]).norm(dim=-1)
        
        errors = ((bond_lengths - self._bond_lengths).abs() - threshold).relu()
        return errors.pow(l).sum() / atom_locations.shape[0]
    
    def _collision_block(self, atom_locations, start, stop, padding):
        distances = (atom_locations[:, start:stop, None, :] - atom_locations[:, None, :, :]).norm(dim=-1)
        
        atom_count = atom_locations.shape[1]
        
        # The same mask applies to every ensemble member.
        mask = atom_locations.new_zeros((stop - start, atom_count))
        
        diagonal = torch.arange(start, stop, device=atom_locations.device)
        mask[diagonal - start, diagonal] = 3
        
        first = self._bonds[:, 0]
        second = self._bonds[:, 1]
        selected = (first >= start) & (first < stop)
        mask[first[selected] - start, second[selected]] = 3
        
        selected = (second >= start) & (second < stop)
        mask[second[selected] - start, first[selected]] = 3
        
        distances = distances + mask
        
        collision_distances = self._atom_covalent_r[start:stop, None] + self._atom_covalent_r[None, :]
        
        # Keep the original maximum across the ensemble
        violations = (collision_distances + padding - distances).max(dim=0)[0].relu()
        return violations.sum()
    
    def collision_loss(self, atom_locations, padding = 0.4):
        batch_size, atom_count = atom_locations.shape[:2]
        
        if batch_size == 0:
            raise ValueError("Collision loss requires at least one sample.")
            
        total = atom_locations.new_zeros((), dtype=self._atom_covalent_r.dtype)
        
        for start in range(0, atom_count, self._collision_chunk_size):
            stop = min(start + self._collision_chunk_size, atom_count)
            
            if torch.is_grad_enabled() and atom_locations.requires_grad:
                block_loss = checkpoint(self._collision_block, atom_locations, 
                                        start, stop, padding, use_reentrant=False)
            else:
                block_loss = self._collision_block(atom_locations, start, stop, padding)
                
            total = total + block_loss
        
        return total / batch_size
    
    def get_bond_loss(self, atom_locations):
        bond_loss = self.bond_length_loss(atom_locations)

        if self.include_collision:        
            collision_loss = self.collision_loss(atom_locations)
        else:
            collision_loss = atom_locations.new_zeros(())
        
        self._last_bond_length_loss = bond_loss.detach().item()
        self._last_collision_loss = collision_loss.detach().item()
        
        return bond_loss + collision_loss
    
    def __call__(self, x_0_hat, time, structures=None, i=None, step=None):
        return self.get_bond_loss(x_0_hat), None
    
    def wandb_log(self, x_0_hat):
        return {"bond length loss": self._last_bond_length_loss, 
                "collision loss": self._last_collision_loss}
    
    
class LigandGeometryLossFunction(AbstractLossFunction):
    """
    Local ligand geometry and automatic protein-ligand attachment penalties.
    """
    
    def __init__(self, atom_array, ligand_mask, protein_mask, device, 
                 excluded_attachment_pairs=(), bond_weight=0.0, angle_weight=0.0, 
                 attachment_weight=0.0, bond_tolerance_A=0.1, 
                 angle_tolerance_deg=10.0, attachment_tolerance_A=0.2):
        self.atom_count = len(atom_array)
        self.bond_weight = float(bond_weight)
        self.angle_weight = float(angle_weight)
        self.attachment_weight = float(attachment_weight)
        
        self.bond_tolerance = float(bond_tolerance_A)
        self.angle_tolerance = float(angle_tolerance_deg)
        self.attachment_tolerance = float(attachment_tolerance_A)
        
        for name, value in (("bond_weight", self.bond_weight), 
                            ("angle_weight", self.angle_weight), 
                            ("attachment_weight", self.attachment_weight), 
                            ("bond_tolerance_A", self.bond_tolerance), 
                            ("attachment_tolerance_A", self.attachment_tolerance)):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
                
        if not np.isfinite(self.angle_tolerance) or not 0 <= self.angle_tolerance < 180:
            raise ValueError("angle_tolerance_deg must be in [0, 180).")
            
        ligand = np.asarray(ligand_mask, dtype=bool)
        protein = np.asarray(protein_mask, dtype=bool)
        
        if ligand.shape != (self.atom_count,) or protein.shape != ligand.shape:
            raise ValueError("Geometry masks must have one entry per model atom.")
            
        if np.any(ligand & protein):
            raise ValueError("Ligand and protein masks overlap.")
            
        if atom_array.bonds is None:
            raise ValueError("Ligand geometry requires thhe model bond topology.")
            
        topology = np.asarray(atom_array.bonds.as_array())[:, :2]
        pairs = sorted({tuple(sorted(map(int, pair))) for pair in topology})
        excluded = {tuple(sorted(map(int, pair))) for pair in excluded_attachment_pairs}
        
        internal = []
        attachments = []
        adjacency = {}
        
        for a, b in pairs:
            # Reference geometry applies within one ligand residue/copy
            same_residue = (atom_array.chain_id[a] == atom_array.chain_id[b] 
                            and atom_array.res_id[a] == atom_array.res_id[b] 
                            and atom_array.label_entity_id[a] == atom_array.label_entity_id[b])
            
            if ligand[a] and ligand[b] and same_residue:
                internal.append((a, b))
                adjacency.setdefault(a, set()).add(b)
                adjacency.setdefault(b, set()).add(a)
            elif ligand[a] or ligand[b]:
                if (a, b) not in excluded:
                    attachments.append((a, b))
        
        angles = [(a, center, b) 
                  for center, neighbors in sorted(adjacency.items()) 
                  for a, b in combinations(sorted(neighbors), 2)]
        
        internal = np.asarray(internal, dtype=np.int64).reshape(-1, 2)
        attachments = np.asarray(attachments, dtype=np.int64).reshape(-1, 2)
        angles = np.asarray(angles, dtype=np.int64).reshape(-1, 3)
        
        targets = np.empty(0)
        angle_targets = np.empty(0)
        
        if len(internal):
            categories = atom_array.get_annotation_categories()
            
            if "ref_pos" not in categories or "ref_mask" not in categories:
                raise ValueError("Missing Protenix ref_pos/ref_mask ligand annotations.")
                
            reference = np.asarray(atom_array.ref_pos, dtype=float)
            valid = np.asarray(atom_array.ref_mask, dtype=bool)
            used = np.unique(internal)
            
            if reference.shape != (self.atom_count, 3) or valid.shape != ligand.shape:
                raise ValueError("Invalid reference geometry array shapes.")
                
            if not valid[used].all() or not np.isfinite(reference[used]).all():
                raise ValueError("Missing or nonfinite ligand reference coordinates.")
                
            targets = np.linalg.norm(reference[internal[:, 0]] - reference[internal[:, 1]], axis=-1)
            
            if np.any(targets < 1e-6):
                raise ValueError("Ligand reference contains a zero-length bond.")
                
            if len(angles):
                u = reference[angles[:, 0]] - reference[angles[:, 1]]
                v = reference[angles[:, 2]] - reference[angles[:, 1]]
                cosine = np.sum(u * v, axis=-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
                angle_targets = np.arccos(np.clip(cosine, -1.0, 1.0))
                
        attachment_targets = []
        
        for a, b in attachments:
            radii = [gemmi.Element(str(atom_array.element[index])).covalent_r for index in (a, b)]
            
            if any(not np.isfinite(radius) or radius <= 0 for radius in radii):
                raise ValueError(f"Invalid attachment covalent radii "
                                 f"for atom {a}, {b}.")
                
            attachment_targets.append(sum(radii))
            
        def indices(values):
            return torch.as_tensor(values, device=device, dtype=torch.long)
        
        def floats(values):
            return torch.as_tensor(values, device=device, dtype=torch.float32)
        
        tolerance = np.deg2rad(self.angle_tolerance)
        
        self.bonds = indices(internal)
        self.angles = indices(angles)
        self.attachments = indices(attachments)
        
        self.bond_targets = floats(targets)
        self.angle_targets = floats(np.rad2deg(angle_targets))
        
        # compare angle cosines during guidance to avoid acos gradients
        self.cos_lower = floats(np.cos(np.minimum(np.pi, angle_targets + tolerance)))
        self.cos_upper = floats(np.cos(np.maximum(0.0, angle_targets - tolerance)))
        
        self.attachment_targets = floats(attachment_targets)
        self.last_terms = {}
        
        internal_pair_set = {tuple(map(int, pair)) for pair in internal}
        self.counts = {"ligand_bonds": len(internal), "ligand_angles": len(angles), 
                       "automatic_attachments": len(attachments), 
                       "attachments_overridden_by_csv": sum(pair in excluded 
                                                            for pair in pairs 
                                                            if ((ligand[pair[0]] or ligand[pair[1]]) 
                                                                and pair not in internal_pair_set
                                                                )
                                                            )
                       }
    def _values(self, coordinates):
        bond_lengths = (coordinates[:, self.bonds[:, 0]] 
                        - coordinates[:, self.bonds[:, 1]]).norm(dim=-1)
        
        attachment_lengths = (coordinates[:, self.attachments[:, 0]] 
                              - coordinates[:, self.attachments[:, 1]]).norm(dim=-1)
        
        u = coordinates[:, self.angles[:, 0]] - coordinates[:, self.angles[:, 1]]
        v = coordinates[:, self.angles[:, 2]] - coordinates[:, self.angles[:, 1]]
        
        denominator = (u.norm(dim=-1) * v.norm(dim=-1)).clamp_min(1e-8)
        
        cosine = ((u * v).sum(dim=-1) / denominator).clamp(-1.0, 1.0)
        
        return bond_lengths, attachment_lengths, cosine
    
    def __call__(self, x_0_hat, time, structures=None, i=None, step=None):
        bond, attachment, cosine = self._values(x_0_hat)
        zero = x_0_hat[:, :0, :].sum()
        
        def penalty(error):
            if not error.numel():
                return zero
            
            # Sum within each microstate, then average across the ensemble
            return error.square().sum() / error.shape[0]
        
        terms = {"ligand_bond": penalty((bond - self.bond_targets).abs().sub(self.bond_tolerance).relu()),
                 "ligand_angle": penalty((self.cos_lower - cosine).relu() + (cosine - self.cos_upper).relu()),
                 "ligand_attachment": penalty((attachment - self.attachment_targets).abs().sub(self.attachment_tolerance).relu())}
        
        self.last_terms = {name: value.detach() for name, value in terms.items()}
        
        total = self.bond_weight * terms["ligand_bond"] + self.angle_weight * terms["ligand_angle"] + self.attachment_weight * terms["ligand_attachment"]
        
        return total, None
    
    def wandb_log(self, x_0_hat):
        return self.last_terms
    
    @torch.no_grad()
    def geometry_report(self, coordinates):
        """
        Microstate stats; angle deviations in degrees
        """
        bond, attachment, cosine = self._values(coordinates)
        
        deviations = (
            ("ligand_bond", (bond - self.bond_targets).abs(), self.bond_tolerance, "A"),
            ("ligand_angle", (torch.rad2deg(torch.acos(cosine)) - self.angle_targets).abs(), self.angle_tolerance, "deg"),
            ("ligand_attachment", (attachment - self.attachment_targets).abs(), self.attachment_tolerance, "A")
            )
        
        rows = []
        for name, error, tolerance, unit in deviations:
            array = error.cpu().numpy()
            
            for ms, values in enumerate(array):
                rows.append({"microstate": ms, "term": name, 
                             "count": len(values), 
                             "outside_tolerance": int(np.count_nonzero(values > tolerance + 1e-5)),
                             "mean_abs_deviation": float(values.mean()) if len(values) else None,
                             "max_abs_deviation": float(values.max()) if len(values) else None,
                             "tolerance": tolerance, "unit": unit})
                
        return pd.DataFrame(rows)
                
