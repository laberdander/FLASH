"""
Analysis helpers built on top of FLASH_PLOT.

FLASHPLOT2d_analyse
    Extracts characteristic quantities from a 1D lineout of a laser-plasma
    simulation (critical density position, maximum electron temperature,
    shock position, maximum pressure) and can annotate existing plots with them.
FLASHPLOT2d_raytrace
    Reads the laser ray data (RayData) that FLASH's ray tracer writes into
    the HDF5 output. Not working at the moment, see README "Known issues".

All positions are in µm and all quantities in the units of
FLASH_PLOT.FlashPlot2D.var_dict (g/cm^3, eV, 1/cm^3, Mbar).
"""
import sys
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
# import pandas as pd
import scipy.constants as const
from scipy import interpolate
from scipy import optimize


# Location of FLASH_PLOT.py on the GSI cluster; elsewhere FLASH_PLOT must be importable by other means.
sys.path.insert(0, '/lustre/phx/lwegert/Data_Analysis')
plt.rcParams.update({'font.size': 20})
plt.rc('legend', fontsize=12)

import FLASH_PLOT

class FLASHPLOT2d_analyse:
    """
    Analysis of one lineout (ray) of a FLASH simulation.
    """
    def __init__(self, plotter2d, ray, plot_dict):
        """
        :param plotter2d: FLASH_PLOT.FlashPlot2D (or FlashPlot1D); the loaded plot file
        :param ray: yt ray from plotter2d.data_1d(); the lineout to analyse
        :param plot_dict: dict; axis limits used by the analyse_* methods to place
            lines and labels. Keys: 'dens_xmin', 'dens_xmax', 'dens_ymin', 'dens_ymax'
            (analyse_shock_pos) and 'nele_xmin', 'nele_ymin' (analyse_crit_dens).
            Can be empty if only the find_* methods are used.
        """
        self.plotter2d = plotter2d
        self.ray = ray
        self.plot_dict = plot_dict


    def find_critical_density(self, bracket = [500, 1000],wavelength=5.27e-7):
        """
        Finds where the electron density crosses the critical density of the laser,
        n_c = eps_0 * m_e * omega^2 / e^2.

        :param bracket: [float, float]; x range in µm that contains exactly one crossing
            (passed to scipy.optimize.root_scalar)
        :param wavelength: float; laser wavelength in m, default 527 nm
        :return: (x_crit in µm, n_crit in 1/cm^3)
        """
        x, nele = self.plotter2d.data_numpy_1d(self.ray, 'nele')
        ang_freq = const.c / wavelength * 2*const.pi
        crit_dens = const.epsilon_0 * const.electron_mass / const.elementary_charge**2 * ang_freq**2 * 1e-6
        f = interpolate.interp1d(x, nele - crit_dens)
        sol = optimize.root_scalar(f, bracket=bracket)
        print('Critical Density (' + str(crit_dens) + ' 1/cc) at x = ' + str(sol.root) + ' um')
        return sol.root, crit_dens 


    def find_max_temp(self):
        """
        :return: (x in µm, maximum electron temperature in eV) on the lineout
        """
        x, tele = self.plotter2d.data_numpy_1d(self.ray, 'tele')
        ind_tele_max = np.argmax(tele)
        x_tele_max = x[ind_tele_max]
        tele_max = np.max(tele)
        print('Maximum electron temperature: ' + str(tele_max) + ' eV, at x: ' + str(x_tele_max) + ' um')
        return x_tele_max, tele_max


    def find_shock_wave_pos(self):
        """
        Estimates the shock front position from the density profile.

        The profile up to 10 cells past the density maximum is fitted with a cubic
        spline; the shock position is where the spline's slope is steepest.
        This assumes the shock runs towards increasing x.

        :return: (x_shock in µm, density at x_shock in g/cm^3,
                  x of the density maximum in µm, maximum density in g/cm^3)
        """
        x, dens = self.plotter2d.data_numpy_1d(self.ray, 'dens')
        ind_dens_max = np.argmax(dens)
        x_dens_max = x[ind_dens_max]
        dens_max = dens[ind_dens_max]
        x = x[:(ind_dens_max+10)]
        dens = dens[:(ind_dens_max+10)]
        spl = interpolate.InterpolatedUnivariateSpline(x, dens, k=3)
        x_dens = np.linspace(x[0], x[-1], 1000)
        ind_shock_pos = np.argmax(spl.derivative()(x_dens))
        x_shock_pos = x_dens[ind_shock_pos]
        dens_shock_pos = spl(x_shock_pos)
        print('Position of shock wave: ' + str(x_shock_pos) + ' um    (density: ' + str(dens_shock_pos) + ' g/cc)')
        print('Maximum density: ' + str(dens_max) + ' g/cc)')
        return x_shock_pos, dens_shock_pos, x_dens_max, dens_max


    def find_max_pressure(self):
        """
        :return: (x in µm, maximum pressure in Mbar) on the lineout
        """
        x, pres = self.plotter2d.data_numpy_1d(self.ray, 'pres')
        ind_pres_max = np.argmax(pres)
        pres_max = pres[ind_pres_max]
        x_pres_max = x[ind_pres_max]
        print('Maximum Pressure: ' + str(pres_max) + ' Mbar, at x: ' + str(x_pres_max) + ' um')
        return x_pres_max, pres_max


    def analyse_shock_pos(self, ax, plot=True):
        """
        Runs find_shock_wave_pos and find_max_pressure and, if plot is True, draws
        dashed lines at the maximum density, the shock position and the pressure
        maximum onto ax (a density plot), with text labels.

        :param ax: matplotlib.axes.Axes; axis that already shows the density lineout
        :param plot: bool; False only prints the results
        :return: ax
        """
        shock_pos, dens_shock_pos, x_dens_max, dens_max = self.find_shock_wave_pos()
        x_max_pres, max_pres = self.find_max_pressure()
        if plot:
            dens_xmin = self.plot_dict['dens_xmin']
            dens_xmax = self.plot_dict['dens_xmax']
            dens_ymin = self.plot_dict['dens_ymin']
            dens_ymax = self.plot_dict['dens_ymax']
            ax.hlines(dens_max, dens_xmin, x_dens_max, linestyles='dashed')
            ax.vlines(shock_pos, dens_ymin, dens_shock_pos, linestyles='dashed')
            ax.vlines(x_max_pres, dens_ymin, dens_ymax, linestyles='dashed', colors='red')
            ax.annotate('Shock position:  ' + str(round(shock_pos, 1)) + r'$ \mu m$',
                        xy=(shock_pos, dens_shock_pos),
                        xytext=(shock_pos+0.5, 0.3))
            ax.annotate(str(round(dens_max, 2)) + ' g/cc',
                        xy=(x_dens_max, dens_max),
                        xytext=(dens_xmin+1, dens_max + (dens_ymax-dens_ymin)*0.05))
            ax.annotate('Max Pressure:  ' + str(round(max_pres, 1)) + ' Mbar',
                        xy=(x_max_pres, dens_max),
                        xytext=(x_max_pres + (dens_xmax-dens_xmin)*0.05, dens_ymax-0.5))
        return ax

    def analyse_crit_dens(self, ax, bracket = [800, 1000],wavelength=5.27e-7, plot=True):
        """
        Runs find_critical_density and, if plot is True, marks the critical density
        and its position on ax (an electron density plot).

        :param ax: matplotlib.axes.Axes; axis that already shows the nele lineout
        :param bracket, wavelength: see find_critical_density
        :param plot: bool; False only prints the results
        :return: ax
        """
        x_crit_dens, crit_dens = self.find_critical_density(bracket = bracket, wavelength=wavelength)
        x_max_pres, max_pres = self.find_max_pressure()
        if plot:
            ax.hlines(crit_dens, self.plot_dict['nele_xmin'], x_crit_dens, linestyles='dashed')
            ax.vlines(x_crit_dens, self.plot_dict['nele_ymin'], crit_dens, linestyles='dashed')
            ax.annotate(r'$z_{crit} = $' + str(round(x_crit_dens, 1)) + r'$ \mu m$',
                        xy=(x_crit_dens, crit_dens),
                        xytext=(x_crit_dens + 10, self.plot_dict['nele_ymin'] + self.plot_dict['nele_ymin']))
        return ax


    def analyse_max_temp(self, ax, plot=True):
        """
        Runs find_max_temp and, if plot is True, labels the maximum on ax
        (an electron temperature plot).

        :return: ax
        """
        x_max_temp, max_temp = self.find_max_temp()
        if plot:
            # ax.hlines(max_temp, self.plot_dict['tele_xmin'], x_max_temp, linestyles='dashed')
            # ax.vlines(x_max_temp, self.plot_dict['tele_ymin'], max_temp, linestyles='dashed')
            ax.annotate(r'$T_{max} = $' + str(round(max_temp, 0)) + ' eV',
                        xy=(x_max_temp, max_temp),
                        xytext=(x_max_temp - 10, max_temp + 100))
        return ax



class FLASHPLOT2d_raytrace:
    """
    Reads laser ray paths from a FLASH HDF5 file that contains a RayData dataset
    (written when ray data output of the laser ray tracer is switched on).

    Each row of RayData is (ray tag, x, y, z, power). The rows are grouped by
    tag so that every ray becomes one path.

    Note: needs PyTables (``import tables``), which this module does not import yet.
    """

    def __init__(self, filename):
        """
        :param filename: string; path of the HDF5 file with the RayData dataset
        """
        self.file = filename

    def ray_data(self):
        """
        Reads RayData and sorts it into one path per ray.

        :return: (final_data, ray_number, loc_counter_array)
            final_data: np.array of shape (ray_number, max points per ray, 5),
                columns (tag, x, y, z, power) in FLASH units (cm, erg/s);
                unused entries of shorter rays are left uninitialised
            ray_number: int; number of rays
            loc_counter_array: list of int; number of points of each ray
        """
        h5file = tables.open_file(self.file, "r")
        data = h5file.root.RayData[:, :]
        nrow = data.shape[0]
        h5file.close()

        tags = data[:, 0]
        indx = tags.argsort(kind='mergesort')

        sorted_data = np.empty((nrow, 5))
        for i in range(len(indx)):
            sorted_data[i, :] = data[indx[i], :]
        # print(sorted_data)
        print(sorted_data.shape)
        ray_number = 0
        i_prev = 32.0
        loc_counter = 0
        loc_counter_array = []
        for i in sorted_data[:, 0]:
            if i != i_prev:
                loc_counter_array.append(loc_counter)
                # print('i            ' + str(i))
                # print('i_prev       ' + str(i_prev))
                ray_number += 1
                i_prev = i
                # print('loc_counter  ' + str(loc_counter))
                loc_counter = 0
            loc_counter += 1
        print(len(loc_counter_array))
        print(loc_counter_array)
        final_data = np.empty((ray_number, max(loc_counter_array), 5))

        f = 0
        for i in range(ray_number):
            for j in range(loc_counter_array[i]):
                final_data[i, j, :] = sorted_data[f+j, :]
            f += loc_counter_array[i]
        print(final_data.shape)
        return final_data, ray_number, loc_counter_array


    def plot_rays(self):
        """
        3D scatter plot of all ray paths: x, y and power.
        """
        final_data, ray_number, loc_counter_array = self.ray_data(self.file)
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        for i in range(ray_number):
            ax.scatter(final_data[i, :, 1], final_data[i, :, 2], final_data[i, :, 4])
        return fig, ax


    def find_central_ray(self, data, number):
        """
        Returns the index of the ray whose x coordinate (at its third stored point)
        is closest to 0, i.e. the ray closest to the axis. Rays at exactly x = 0 are skipped.

        :param data, number: final_data and ray_number from ray_data()
        :return: int; ray index
        """
        final_data, ray_number = data, number

        x_list = np.empty(ray_number)
        i_list = np.empty(ray_number)
        for i in range(ray_number):
            x_list[i] = final_data[i, 2, 1]
            i_list[i] = i
        filter_list = x_list[x_list != 0.0]
        ind_list = i_list[x_list != 0.0]
        x_0_ind = np.argmin(np.absolute(filter_list))
        return int(ind_list[x_0_ind])


    def plot_central_ray(self, ray_number):
        """
        Plots the normalised power of the central ray against its y position in µm.
        The ray_number argument is not used.

        :return: (fig, ax)
        """
        final_data, ray_number, loc_counter_array = self.ray_data()
        ind = self.find_central_ray(final_data, ray_number)
        fig = plt.figure()
        ax = fig.add_subplot()
        x = final_data[ind, :, 2]*10000
        ray_power = final_data[ind, :, 4]
        ax.plot(x, ray_power/max(ray_power))
        return fig, ax