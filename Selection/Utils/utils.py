import uproot as up
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import mplhep as hep

#plt.style.use(hep.style.LHCb1)

## \brief Opens a ROOT file and retrieves the specified tree.
#  \param file_path The path to the ROOT file.
#  \param tree_name The name of the tree to retrieve.
#  \return A pandas DataFrame containing the tree data.
def open_root_file(file_path, tree_name):
    """Open a ROOT file and return the specified tree."""
    file = up.open(file_path, library="pd")
    tree = file[tree_name]
    return tree

## \brief Opens multiple ROOT files and retrieves the specified trees.
#  \param file_paths A list of paths to the ROOT files.
#  \param tree_name The name of the tree to retrieve from each file.
#  \return A list of pandas DataFrames, each containing the tree data from a file.
def open_all_root_files(file_paths, tree_name):
    """Open multiple ROOT files and return a list of specified trees."""
    trees = [open_root_file(fp, tree_name) for fp in file_paths]
    return trees

## \brief Plots the mass distribution from a list of trees.
#  \param trees A list of pandas DataFrames containing the tree data.
#  \param mass_variable The name of the mass variable to plot.
#  \param bins The number of bins for the histogram (default: 100).
#  \param range The range of the histogram (default: (0, 6000)).
#  \param kwargs Additional arguments for the `plt.hist` function.
def plot_mass_distribution(trees, mass_variable, bins=100, range=(0, 6000), **kwargs):
    """Plot the mass distribution from a list of trees."""
    plt.figure(figsize=(10, 6))

    def getcampaign(tree):
        """Extract the campaign information from the tree's file path."""
        file_path = str(tree._file)
        # Assuming the campaign is part of the file path, e.g., "sprucing24c2_md"
        parts = file_path.split('/')
        for part in parts:
            if part.startswith("sprucing"):
                return part
        return "Unknown"

    
    for tree in trees:
        mass_data = tree[mass_variable].array(library="pd")
        plt.hist(mass_data, bins=bins, range=range, alpha=0.5, label=getcampaign(tree ), **kwargs)
    
    plt.xlabel('Mass (MeV/c²)')
    plt.ylabel('Entries')
    plt.title('Mass Distribution')
    plt.legend()
    plt.grid()
    plt.show()

## \brief Merges multiple trees into a single dataset.
#  \param trees A list of pandas DataFrames containing the tree data.
#  \param branches A list of branch names to include in the merged dataset.
#  \return A pandas DataFrame containing the merged data.
def merge_trees(trees,branches):
    """Merge multiple trees into a single dataset. using pandas DataFrame"""
    import pandas as pd
    data_frames = [tree.arrays(branches,library="pd") for tree in trees]
    merged_data = pd.concat(data_frames, ignore_index=True)
    return merged_data
   
## \brief Plots a histogram of the given data.
#  \param data The data to plot.
#  \param bins The number of bins for the histogram.
#  \param title The title of the plot.
#  \param xlabel The label for the x-axis.
#  \param ylabel The label for the y-axis.
def plot_histogram(data, bins, title, xlabel, ylabel):
    """Plot a histogram of the given data."""
    plt.hist(data, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(axis='y', alpha=0.75)
    plt.show()

## \brief Plots histograms of a variable separated by charge.
#  \param data A pandas DataFrame containing the data.
#  \param variable The name of the variable to plot.
#  \param bins The number of bins for the histogram.
#  \param title The title of the plot.
#  \param xlabel The label for the x-axis.
#  \param ylabel The label for the y-axis.
def plot_histogram_by_charge(data, variable, bins, title, xlabel, ylabel):
    """
    Plots histograms of a variable separated by charge.

    Parameters
    ----------
    data : pandas.DataFrame
        The input data containing the variable and charge information.
    variable : str
        The name of the variable to plot.
    bins : int
        The number of bins for the histogram.
    title : str
        The title of the plot.
    xlabel : str
        The label for the x-axis.
    ylabel : str
        The label for the y-axis.
    """
    charges = data['B_CHARGE'].unique()
    plt.figure(figsize=(10, 6))

    for charge in charges:
        subset = data[data['B_CHARGE'] == charge]
        plt.hist(subset[variable], bins=bins, alpha=0.5, label=f"Charge: {charge}")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(axis='y', alpha=0.75)
    plt.show()

## \brief Plots histograms of a variable separated by charge.
#  \param data A pandas DataFrame containing the data.
#  \param variable The name of the variable to plot.
#  \param bins The number of bins for the histogram.
#  \param title The title of the plot.
#  \param xlabel The label for the x-axis.
#  \param ylabel The label for the y-axis.
def plot_dalitz(data, x_var, y_var, x_bins, y_bins, title, xlabel, ylabel):
    """Plot a Dalitz plot of the given data."""
    plt.hist2d(data[x_var], data[y_var], bins=[x_bins, y_bins], cmap='viridis')
    plt.colorbar(label='Counts')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid()
    plt.show()

## \brief Adds symmetric Dalitz plot variables to the DataFrame.
#  \param df A pandas DataFrame containing the data.
#  \param var1 The name of the first Dalitz variable.
#  \param var2 The name of the second Dalitz variable.
#  \return The updated DataFrame with symmetric Dalitz variables added.
def add_symdp_vars_to_df(df, var1, var2):
    """Add symmetric Dalitz plot variables to the DataFrame."""
    import numpy as np
    symdp = np.random.rand(len(df)) < 0.5  
    var1_new = df[var1].copy()
    var2_new = df[var2].copy()
    var1_new[symdp], var2_new[symdp] = df[var2][symdp], df[var1][symdp]
    df[f"{var1}_SYM"] = var1_new
    df[f"{var2}_SYM"] = var2_new
    return df

## \brief Adds folded Dalitz plot variables to the DataFrame.
#  \param df A pandas DataFrame containing the data.
#  \param var1 The name of the first Dalitz variable.
#  \param var2 The name of the second Dalitz variable.
#  \param name_low The name of the new column for the lower variable.
#  \param name_high The name of the new column for the higher variable.
#  \return The updated DataFrame with folded Dalitz variables added.
def add_folded_vars_to_df(df, var1, var2, name_low, name_high):
    import pandas as pd

    # Máscaras para comparação
    mask1 = df[var1] <= df[var2]
    mask2 = df[var2] < df[var1]

    vlow1 = df.loc[mask1, var1]
    vlow2 = df.loc[mask2, var2]
    vhigh1 = df.loc[mask1, var2]
    vhigh2 = df.loc[mask2, var1]

    # Concatena os valores mantendo o índice
    vlow = pd.concat([vlow1, vlow2]).sort_index()
    vhigh = pd.concat([vhigh1, vhigh2]).sort_index()

    print(len(df[var1]),len(df[var2]))
    print(len(vlow1),len(vhigh1))
    print(len(vlow2),len(vhigh2))

    # Adiciona ao DataFrame
    df[name_low] = vlow
    df[name_high] = vhigh

    return df


## \brief Plots Dalitz plots separated by charge.
#  \param data A pandas DataFrame containing the data.
#  \param x_var The name of the x-axis variable.
#  \param y_var The name of the y-axis variable.
#  \param x_bins The number of bins for the x-axis.
#  \param y_bins The number of bins for the y-axis.
#  \param title The title of the plot.
#  \param xlabel The label for the x-axis.
#  \param ylabel The label for the y-axis.
def plot_dalitz_by_charge(data, x_var, y_var, x_bins, y_bins, title, xlabel, ylabel):
    """Plot Dalitz plots separated by charge."""
    charges = data['B_CHARGE'].unique()
    plt.figure(figsize=(12, 6))
    #import log norm
    from matplotlib.colors import LogNorm
    
    for i, charge in enumerate(charges):
        plt.subplot(1, len(charges), i + 1)
        subset = data[data['B_CHARGE'] == charge]
        s13 = subset[x_var]**2/1e6  # Convert to (GeV/c²)²
        s23 = subset[y_var]**2/1e6  # Convert to (GeV/c²)²
        plt.hist2d(s13,s23, bins=[x_bins, y_bins], cmap='viridis', norm=LogNorm())
        plt.colorbar(label='Counts')
        plt.title(f"{title} (Charge: {charge})")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid()
    
    plt.tight_layout()
    plt.show()


def pCalc(energy, massSq):
    """
    Momentum calculation in the two-body rest frame:
        p = sqrt(E^2 - m^2)

    Parameters
    ----------
    energy : float
        Energy of the particle in the given frame
    massSq : float
        Mass squared of the particle

    Returns
    -------
    float
        Momentum value (non-negative)
    """
    arg = energy**2 - massSq
    return np.sqrt(arg) if arg > 0.0 else 0.0

def withinDPLimits2(m13Sq, m23Sq, m1, m2, m3):
    """
    Same as withinDPLimits, but testing whether the m13Sq
    variable is within the kinematic boundary for the given m23Sq.
    """

    # Now compute local limits for m13Sq
    m23 = np.sqrt(m23Sq)
    m1Sq_ = m1**2
    m2Sq_ = m2**2
    m3Sq_ = m3**2
    mParentSq_ = 5.27934**2

    e3Cms23 = (m23Sq - m2Sq_ + m3Sq_) / (2.0 * m23)
    p3Cms23 = pCalc(e3Cms23, m3Sq_)

    e1Cms23 = (mParentSq_ - m23Sq - m1Sq_) / (2.0 * m23)
    p1Cms23 = pCalc(e1Cms23, m1Sq_)

    term = 2.0 * e3Cms23 * e1Cms23 + m1Sq_ + m3Sq_

    m13SqLocMin = term - 2.0 * p3Cms23 * p1Cms23
    m13SqLocMax = term + 2.0 * p3Cms23 * p1Cms23

    # Check whether m13Sq lies within the local limits
    return m13SqLocMin < m13Sq < m13SqLocMax


## \brief Computes the Dalitz plot boundaries for a 3-body decay.
#  \param mB The mass of the decaying particle B.
#  \param m1 The mass of the first final state particle.
#  \param m2 The mass of the second final state particle.
#  \param m3 The mass of the third final state particle.
#  \param npoints The number of points to draw the contour (default: 200).
#  \param folded Whether to return only the folded region with s23 >= s13 (default: False).
#  \return Arrays of s13 and corresponding minimum and maximum s23 values forming the Dalitz boundary.
def dalitz_contour(mB, m1, m2, m3, npoints=200, folded=False):
    """
    Compute the Dalitz plot boundaries in terms of s13 and s23 for a 3-body decay B -> 1 + 2 + 3.

    Parameters
    ----------
    mB : float
        Mass of the decaying particle B
    m1, m2, m3 : float
        Masses of the three final state particles
    npoints : int
        Number of points to draw the contour
    folded : bool
        If True, return only the folded region with s23 >= s13

    Returns
    -------
    s13_vals, s23_min_vals, s23_max_vals : arrays
        Arrays of s13 and corresponding minimum and maximum s23 values forming the Dalitz boundary
    """
    s13_min = (m1 + m3)**2
    s13_max = (mB - m2)**2
    s13_vals = np.linspace(s13_min, s13_max, npoints)

    s23_min_vals = []
    s23_max_vals = []

    for s13 in s13_vals:
        # Energy of particles in the s13 rest frame
        E1_star = (s13 + m1**2 - m3**2) / (2*np.sqrt(s13))
        E2_star = (mB**2 - s13 - m2**2) / (2*np.sqrt(s13))
        p1_star = np.sqrt(np.maximum(E1_star**2 - m1**2, 0))
        p2_star = np.sqrt(np.maximum(E2_star**2 - m2**2, 0))
        
        s23_max = (E1_star + E2_star)**2 - (p1_star - p2_star)**2
        s23_min = (E1_star + E2_star)**2 - (p1_star + p2_star)**2

        if folded:
            # Impose folding: s23 >= s13
            s23_min = max(s23_min, s13)

        s23_min_vals.append(s23_min)
        s23_max_vals.append(s23_max)

    return np.array(s13_vals), np.array(s23_min_vals), np.array(s23_max_vals)

## \brief Plots the Dalitz contour using s12 and s13.
#  \param mB The mass of the decaying particle B.
#  \param m1 The mass of the first final state particle.
#  \param m2 The mass of the second final state particle.
#  \param m3 The mass of the third final state particle.
#  \param ax The matplotlib axis to plot on.
#  \param kwargs Additional arguments for the plotting function.
def plot_dalitz_contour(mB, m1, m2, m3, ax, **kwargs):
    """
    Plot the Dalitz contour using s12 and s13.
    """
    s12, s13_min, s13_max = dalitz_contour(mB, m1, m2, m3, **kwargs)
    ax.plot(s12, s13_min, 'k-', lw=1.5, label='Dalitz boundary')
    ax.plot(s12, s13_max, 'k-', lw=1.5)


## \brief Creates adaptive 2D bins using a decision tree regressor.
#  \param x The x-coordinates of the data points.
#  \param y The y-coordinates of the data points.
#  \param max_bins The maximum number of adaptive bins (default: 25).
#  \return A tuple containing the bin labels and the trained decision tree.
def kd_tree_2d_bins(x, y, max_bins=25):
    """Create adaptive 2D bins using DecisionTreeRegressor."""
    X = np.vstack([x, y]).T
    y_target = x + y  # dummy target
    tree = DecisionTreeRegressor(max_leaf_nodes=max_bins, min_samples_leaf=len(x)//max_bins)
    tree.fit(X, y_target)
    labels = tree.apply(X)
    return labels, tree

## \brief Retrieves the rectangle coordinates for each leaf in the decision tree.
#  \param tree The decision tree used for adaptive binning.
#  \param X The input data points (2D array with shape (n_samples, 2)).
#  \return A dictionary where keys are leaf node indices and values are tuples of (xmin, xmax, ymin, ymax).
def get_leaf_regions(tree, X):
    """Get rectangle coordinates for each leaf."""
    "tentar mudar essa aqui para verificar se os limites estão dentro do DP"
    regions = {}
    tree_ = tree.tree_
    feature = tree_.feature
    threshold = tree_.threshold

    def recurse(node, xmin, xmax, ymin, ymax):
        if feature[node] == 0:
            recurse(tree_.children_left[node], xmin, threshold[node], ymin, ymax)
            recurse(tree_.children_right[node], threshold[node], xmax, ymin, ymax)
        elif feature[node] == 1:
            recurse(tree_.children_left[node], xmin, xmax, ymin, threshold[node])
            recurse(tree_.children_right[node], xmin, xmax, threshold[node], ymax)
        else:
            regions[node] = (xmin, xmax, ymin, ymax)
    recurse(0, X[:,0].min(), X[:,0].max(), X[:,1].min(), X[:,1].max())
    return regions


## \brief Assigns each point to a leaf bin of the trained KD-tree or decision tree.
#  \param points The (x, y) coordinates to assign.
#  \param tree The tree fitted with the signal data.
#  \return An array of bin indices corresponding to each point.
def assign_bins_to_tree(points, tree):
    """
    Assign each point in 'points' to a leaf bin of the trained KD-tree.

    Parameters
    ----------
    points : array-like, shape (n_samples, 2)
        The (x, y) coordinates to assign.
    tree : sklearn.KDTree or sklearn.DecisionTreeClassifier-like
        The tree fitted with the signal data.

    Returns
    -------
    labels : np.ndarray
        Array of bin indices corresponding to each point.
    """
    # DecisionTreeClassifier case (commonly used in adaptive binning)
    if hasattr(tree, "apply"):
        return tree.apply(points)

    # KDTree case: assign each point to nearest leaf center
    elif hasattr(tree, "query"):
        dist, idx = tree.query(points, k=1)
        return idx.flatten()

    else:
        raise ValueError("Unsupported tree type. Expected DecisionTreeClassifier or KDTree.")

## \brief Plots adaptive Dalitz charge asymmetry with optional background subtraction, bin counts, and asymmetry values.
#  \param data A pandas DataFrame containing the Dalitz variables and charge information.
#  \param x_var The name of the x-axis variable (e.g., s13).
#  \param y_var The name of the y-axis variable (e.g., s23).
#  \param max_bins The maximum number of adaptive bins.
#  \param title The title of the plot.
#  \param xlabel The label for the x-axis.
#  \param ylabel The label for the y-axis.
#  \param contour Parameters for the Dalitz contour (default: [5.279, 0.493, 0.493, 0.493]).
#  \param data_bkg Background data for subtraction (default: None).
#  \param show_counts Whether to overlay the number of entries per bin on the plot (default: False).
#  \param show_asymmetry Whether to overlay the asymmetry value per bin on the plot (default: False).
#  \param kwargs Additional arguments for the contour plotting function.
def plot_dalitz_charge_asymmetry_adaptive(data, x_var, y_var, max_bins, title, xlabel, ylabel,
                                          contour=[5.279, 0.493, 0.493, 0.493], data_bkg=None,
                                          show_counts=False, show_asymmetry=False, **kwargs):
    """
    Plot adaptive Dalitz charge asymmetry with optional background subtraction, bin counts, and asymmetry values.

    Parameters
    ----------
    data : pandas.DataFrame
        The input data containing the Dalitz variables and charge information.
    x_var : str
        The name of the x-axis variable (e.g., s13).
    y_var : str
        The name of the y-axis variable (e.g., s23).
    max_bins : int
        The maximum number of adaptive bins.
    title : str
        The title of the plot.
    xlabel : str
        The label for the x-axis.
    ylabel : str
        The label for the y-axis.
    contour : list, optional
        Parameters for the Dalitz contour (default: [5.279, 0.493, 0.493, 0.493]).
    data_bkg : pandas.DataFrame, optional
        Background data for subtraction (default: None).
    show_counts : bool, optional
        Whether to overlay the number of entries per bin on the plot (default: False).
    show_asymmetry : bool, optional
        Whether to overlay the asymmetry value per bin on the plot (default: False).
    kwargs : dict
        Additional arguments for the contour plotting function.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    charge_pos = data[data['B_CHARGE'] == 1]
    charge_neg = data[data['B_CHARGE'] == -1]

    s13_pos = charge_pos[x_var]**2 / 1e6
    s23_pos = charge_pos[y_var]**2 / 1e6
    s13_neg = charge_neg[x_var]**2 / 1e6
    s23_neg = charge_neg[y_var]**2 / 1e6

    # Combine all for binning
    x_all = np.concatenate([s13_pos, s13_neg])
    y_all = np.concatenate([s23_pos, s23_neg])

    # Adaptive 2D binning
    labels, tree = kd_tree_2d_bins(x_all, y_all, max_bins)
    regions = get_leaf_regions(tree, np.vstack([x_all, y_all]).T)

    # Initialize arrays for counts and asymmetry
    unique_bins = np.unique(labels)
    asymmetry_map = {}
    counts_map = {}

    # If background is provided, prepare it
    if data_bkg is not None:
        bkg_pos = data_bkg[data_bkg['B_CHARGE'] == 1]
        bkg_neg = data_bkg[data_bkg['B_CHARGE'] == -1]
        s13_pos_bkg = bkg_pos[x_var]**2 / 1e6
        s23_pos_bkg = bkg_pos[y_var]**2 / 1e6
        s13_neg_bkg = bkg_neg[x_var]**2 / 1e6
        s23_neg_bkg = bkg_neg[y_var]**2 / 1e6

        x_bkg_all = np.concatenate([s13_pos_bkg, s13_neg_bkg])
        y_bkg_all = np.concatenate([s23_pos_bkg, s23_neg_bkg])
        # Assign bins using the same tree
        labels_bkg = assign_bins_to_tree(np.vstack([x_bkg_all, y_bkg_all]).T, tree)

    # Compute asymmetry per bin
    for ub in unique_bins:
        mask_pos = ub == labels[:len(s13_pos)]
        mask_neg = ub == labels[len(s13_pos):]
        N_pos = np.sum(mask_pos)
        N_neg = np.sum(mask_neg)

        if data_bkg is not None:
            mask_pos_bkg = ub == labels_bkg[:len(s13_pos_bkg)]
            mask_neg_bkg = ub == labels_bkg[len(s13_pos_bkg):]
            N_pos -= np.sum(mask_pos_bkg)
            N_neg -= np.sum(mask_neg_bkg)

        asymmetry_map[ub] = (-N_pos + N_neg) / (N_pos + N_neg + 1e-10)
        counts = max(N_pos, 0) + max(N_neg, 0)
        counts_map[ub] = counts 
        if counts<0:
            counts_map[ub] = 0
            asymmetry_map[ub] = 0
        if asymmetry_map[ub] > 1 :
            asymmetry_map[ub] = 1
        if asymmetry_map[ub] < -1 :
            asymmetry_map[ub] = -1

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    for ub in unique_bins:
        xmin, xmax, ymin, ymax = regions[ub]
        color = plt.cm.bwr((asymmetry_map[ub] + 1) / 2)  # map [-1,1] -> [0,1]
        rect = plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                              facecolor=color, alpha=0.7)
        ax.add_patch(rect)

        # Overlay counts if show_counts is True
        if show_counts:
            x_center = (xmin + xmax) / 2
            y_center = (ymin + ymax) / 2
            ax.text(x_center, y_center, f"{counts_map[ub]:.0f}",
                    color='black', ha='center', va='center', fontsize=8)

        # Overlay asymmetry if show_asymmetry is True
        if show_asymmetry:
            x_center = (xmin + xmax) / 2
            y_center = (ymin + ymax) / 2
            ax.text(x_center, y_center, f"{asymmetry_map[ub]:.2f}",
                    color='black', ha='center', va='center', fontsize=8)

    ax.set_xlim(x_all.min(), x_all.max())
    ax.set_ylim(y_all.min(), y_all.max())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    sm = plt.cm.ScalarMappable(cmap='bwr')
    sm.set_array(np.array(list(asymmetry_map.values())))
    plt.colorbar(sm, ax=ax, label='ACP RAW')

    if contour:
        plot_dalitz_contour(*contour, ax=ax, **kwargs)

    plt.show()


## \brief Plots an adaptive S_CP Dalitz plot with decision tree bins, Dalitz contour, and optional background subtraction.
#  \param data A pandas DataFrame containing the Dalitz variables and charge information.
#  \param x_var The name of the x-axis variable (e.g., s13).
#  \param y_var The name of the y-axis variable (e.g., s23).
#  \param max_bins The maximum number of adaptive bins.
#  \param title The title of the plot.
#  \param xlabel The label for the x-axis.
#  \param ylabel The label for the y-axis.
#  \param contour Parameters for the Dalitz contour (default: [5.279, 0.493, 0.493, 0.493]).
#  \param data_bkg Background data for subtraction (default: None).
#  \param show_counts Whether to overlay the number of entries per bin on the plot (default: False).
#  \param show_scp Whether to overlay the S_CP value per bin on the plot (default: False).
#  \param kwargs Additional arguments for the contour plotting function.
def plot_dalitz_charge_scp_adaptive(data, x_var, y_var, max_bins, title,
                                    xlabel, ylabel, contour=[5.279, 0.493, 0.493, 0.493],
                                    data_bkg=None, show_counts=False, show_scp=False, **kwargs):
    """
    Adaptive S_CP Dalitz plot with decision tree bins, Dalitz contour,
    and optional background subtraction.

    Parameters
    ----------
    data : DataFrame
        Must have 'B_CHARGE' and x_var/y_var columns.
    x_var, y_var : str
        Column names for the two Dalitz variables.
    max_bins : int
        Maximum number of adaptive bins.
    title : str
        The title of the plot.
    xlabel : str
        The label for the x-axis.
    ylabel : str
        The label for the y-axis.
    contour : list, optional
        Parameters for the Dalitz contour (default: [5.279, 0.493, 0.493, 0.493]).
    data_bkg : DataFrame, optional
        Background dataset with the same structure as `data`.
    show_counts : bool, optional
        Whether to overlay the number of entries per bin on the plot (default: False).
    show_scp : bool, optional
        Whether to overlay the S_CP value per bin on the plot (default: False).
    kwargs : dict
        Additional arguments for the contour plotting function.
    """
    charge_pos = data[data['B_CHARGE'] == 1]
    charge_neg = data[data['B_CHARGE'] == -1]

    s13_pos = charge_pos[x_var]**2 / 1e6
    s23_pos = charge_pos[y_var]**2 / 1e6
    s13_neg = charge_neg[x_var]**2 / 1e6
    s23_neg = charge_neg[y_var]**2 / 1e6

    x_all = np.concatenate([s13_pos, s13_neg])
    y_all = np.concatenate([s23_pos, s23_neg])

    labels, tree = kd_tree_2d_bins(x_all, y_all, max_bins)
    regions = get_leaf_regions(tree, np.vstack([x_all, y_all]).T)

    # Background if provided
    if data_bkg is not None:
        bkg_pos = data_bkg[data_bkg['B_CHARGE'] == 1]
        bkg_neg = data_bkg[data_bkg['B_CHARGE'] == -1]
        s13_pos_bkg = bkg_pos[x_var]**2 / 1e6
        s23_pos_bkg = bkg_pos[y_var]**2 / 1e6
        s13_neg_bkg = bkg_neg[x_var]**2 / 1e6
        s23_neg_bkg = bkg_neg[y_var]**2 / 1e6

        pts_bkg = np.vstack([
            np.concatenate([s13_pos_bkg, s13_neg_bkg]),
            np.concatenate([s23_pos_bkg, s23_neg_bkg])
        ]).T
        labels_bkg = assign_bins_to_tree(pts_bkg, tree)
    else:
        labels_bkg = None

    # Compute global ratio a
    total_pos = len(s13_pos)
    total_neg = len(s13_neg)

    unique_bins = np.unique(labels)
    spc_map = {}
    counts_map = {}

    for ub in unique_bins:
        mask_pos = ub == labels[:total_pos]
        mask_neg = ub == labels[total_pos:]
        N_pos = np.sum(mask_pos)
        N_neg = np.sum(mask_neg)

        if labels_bkg is not None:
            mask_bkg_pos = ub == labels_bkg[:len(s13_pos_bkg)]
            mask_bkg_neg = ub == labels_bkg[len(s13_pos_bkg):]
            N_pos -= np.sum(mask_bkg_pos)
            N_neg -= np.sum(mask_bkg_neg)
            total_pos -= len(s13_pos_bkg)
            total_neg -= len(s13_neg_bkg)

        a = total_neg / (total_pos + 1e-10)
        delta_pos = np.sqrt(max(N_pos, 0))
        delta_neg = np.sqrt(max(N_neg, 0))
        denom = np.sqrt(a * (delta_pos**2 + delta_neg**2 + 1e-10))
        if denom > 0 and a > 0:
            S_CP = (N_neg - a * N_pos) / denom
        else:
            S_CP = 0
        spc_map[ub] = S_CP
        counts = max(N_pos, 0) + max(N_neg, 0)
        if counts<0:
            counts_map[ub] = 0
            spc_map[ub] = 0

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    for ub in unique_bins:
        xmin, xmax, ymin, ymax = regions[ub]
        color = plt.cm.bwr((spc_map[ub] + 3) / 6)  # scale [-3,3] to [0,1]
        rect = plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                             facecolor=color,  alpha=0.7)
        ax.add_patch(rect)

        x_center = (xmin + xmax) / 2
        y_center = (ymin + ymax) / 2

        # Overlay counts if show_counts is True
        if show_counts:
            ax.text(x_center, y_center, f"{counts_map[ub]:.0f}",
                    color='black', ha='center', va='center', fontsize=8)

        # Overlay S_CP if show_scp is True
        if show_scp:
            ax.text(x_center, y_center, f"{spc_map[ub]:.2f}",
                    color='white', ha='center', va='center', fontsize=8)

    if contour:
        plot_dalitz_contour(*contour, ax, **kwargs)

    ax.set_xlim(x_all.min(), x_all.max())
    ax.set_ylim(y_all.min(), y_all.max())
    ax.set_xlabel(r'$s_{13}\ (\mathrm{GeV^2})$')
    ax.set_ylabel(r'$s_{23}\ (\mathrm{GeV^2})$')
    ax.set_title(r'$S_{CP}$ Dalitz Plot')

    sm = plt.cm.ScalarMappable(cmap='bwr')
    sm.set_array(np.array(list(spc_map.values())))
    plt.colorbar(sm, ax=ax, label=r'$S_{CP}$')
    plt.grid(True)
    plt.show()

    
    
