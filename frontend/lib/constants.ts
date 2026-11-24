export const CLASS_NAMES = [
  "Nucleoplasm",
  "Nuclear membrane",
  "Nucleoli",
  "Nucleoli fibrillar center",
  "Nuclear speckles",
  "Nuclear bodies",
  "Endoplasmic reticulum",
  "Golgi apparatus",
  "Peroxisomes",
  "Endosomes",
  "Lysosomes",
  "Intermediate filaments",
  "Actin filaments",
  "Focal adhesion sites",
  "Microtubules",
  "Microtubule ends",
  "Cytokinetic bridge",
  "Mitotic spindle",
  "Microtubule organizing center",
  "Centrosome",
  "Lipid droplets",
  "Plasma membrane",
  "Cell junctions",
  "Mitochondria",
  "Aggresome",
  "Cytosol",
  "Cytoplasmic bodies",
  "Rods & rings",
] as const;

export type ChannelName = "red" | "green" | "blue" | "yellow";
export const CHANNELS: ChannelName[] = ["red", "green", "blue", "yellow"];

export const CHANNEL_INFO: Record<ChannelName, { stain: string; role: string; color: string }> = {
  red: { stain: "Microtubules", role: "Reference marker (cell shape, cytoskeleton)", color: "var(--color-ch-red)" },
  green: { stain: "Protein of interest", role: "The target: where this protein localizes", color: "var(--color-ch-green)" },
  blue: { stain: "Nucleus (DAPI)", role: "Reference marker (nuclear boundary)", color: "var(--color-ch-blue)" },
  yellow: { stain: "Endoplasmic reticulum", role: "Reference marker (ER network)", color: "var(--color-ch-yellow)" },
};

export const DISCLAIMER =
  "This model is a research/educational prototype for protein localization classification. Predictions should not be interpreted as definitive biological conclusions.";

export const RESUME_TARGET_MACRO_F1 = 0.78;

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
