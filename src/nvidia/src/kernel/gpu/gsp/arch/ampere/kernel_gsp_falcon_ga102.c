/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/*!
 * Provides GA102+ specific KernelGsp HAL implementations related to
 * execution of Falcon cores.
 */

#include "gpu/gsp/kernel_gsp.h"

#include "gpu/gpu.h"
#include "gpu/falcon/kernel_falcon.h"

#include "published/ampere/ga102/dev_falcon_v4.h"
#include "published/ampere/ga102/dev_falcon_second_pri.h"
#include "published/ampere/ga102/dev_fbif_v4.h"

extern void LogStr(const char *);
extern void LogHex(unsigned long long);
extern void nvx_openrm_get_time_diag(NvU64 *freqOut, NvU32 *fallbackOut);
#ifndef NVX_FLCN_POLL_LIMIT
/* Diagnostic: bound falcon DMA polling by iteration count, not by the shared
 * thread-state deadline, so a wrong clock cannot end FWSEC early. */
#define NVX_FLCN_POLL_LIMIT 4000000U
#endif

static NV_STATUS
s_dmaTransfer_GA102
(
    OBJGPU *pGpu,
    KernelFalcon *pKernelFlcn,
    NvU32 dest,
    NvU32 memOff,
    RmPhysAddr srcPhysAddr,
    NvU32 sizeInBytes,
    NvU32 dmaCmd
)
{
    NV_STATUS status = NV_OK;
    RMTIMEOUT timeout;
    NvU32 data;
    NvU32 bytesXfered = 0;

    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE, NvU64_LO32(srcPhysAddr >> 8));
    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE1, NvU64_HI32(srcPhysAddr >> 8) & 0x1FF);

    while (bytesXfered < sizeInBytes)
    {
        data = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFMOFFS, _OFFS, dest, 0);
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFMOFFS, data);

        data = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFFBOFFS, _OFFS, memOff, 0);
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFFBOFFS, data);

        // Write the command
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFCMD, dmaCmd);

        // Poll for completion
        data = kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFCMD);

        NvU64 nvxStartNs = 0, nvxEndNs = 0, nvxFreq = 0;
        NvU32 nvxFallback = 0;
        NvU32 nvxPolls = 0;
        NvBool nvxSharedLogged = NV_FALSE;
        (void)osGetCurrentTick(&nvxStartNs);
        gpuSetTimeout(pGpu, GPU_TIMEOUT_DEFAULT, &timeout, 0);
        while(FLD_TEST_DRF(_PFALCON_FALCON, _DMATRFCMD, _IDLE, _FALSE, data))
        {
            NV_STATUS nvxShared = gpuCheckTimeout(pGpu, &timeout);
            if (nvxShared == NV_ERR_TIMEOUT && !nvxSharedLogged)
            {
                nvxSharedLogged = NV_TRUE;
                LogStr("NVX [OPENRM-FLCN-DMA]: shared deadline expired polls=");
                LogHex(nvxPolls);
                LogStr(" bytesXfered=");
                LogHex(bytesXfered);
                LogStr("\n");
            }
            nvxPolls++;
            status = (nvxPolls > NVX_FLCN_POLL_LIMIT) ? NV_ERR_TIMEOUT : NV_OK;
            if (status == NV_ERR_TIMEOUT)
            {
                LogStr("NVX [OPENRM-FLCN-DMA]: poll limit reached polls=");
                LogHex(nvxPolls);
                LogStr("\n");
                NV_PRINTF(LEVEL_ERROR, "Timeout waiting for Falcon DMA to finish\n");
                (void)osGetCurrentTick(&nvxEndNs);
                nvx_openrm_get_time_diag(&nvxFreq, &nvxFallback);
                LogStr("NVX [OPENRM-FLCN-DMA]: timeout srcPA=");
                LogHex(srcPhysAddr);
                LogStr(" bytesXfered=");
                LogHex(bytesXfered);
                LogStr(" size=");
                LogHex(sizeInBytes);
                LogStr(" dmaCmd=");
                LogHex(data);
                LogStr(" elapsedNs=");
                LogHex(nvxEndNs >= nvxStartNs ? nvxEndNs - nvxStartNs : 0);
                LogStr(" qpcFreq=");
                LogHex(nvxFreq);
                LogStr(" qpcFb=");
                LogHex(nvxFallback);
                LogStr(" trfBase=");
                LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE));
                LogStr(" trfBase1=");
                LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE1));
                LogStr(" trfMoffs=");
                LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFMOFFS));
                LogStr(" trfFboffs=");
                LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFFBOFFS));
                LogStr("\n");
                DBG_BREAKPOINT();
                return status;
            }
            osSpinLoop();
            data = kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFCMD);
        }

        bytesXfered += FLCN_BLK_ALIGNMENT;
        dest        += FLCN_BLK_ALIGNMENT;
        memOff      += FLCN_BLK_ALIGNMENT;
    }

    return status;
}

/*!
 * Execute the HS falcon ucode provided in pFlcnUcode on the falcon engine
 * represented by pKernelFlcn and wait for its completion.
 *
 * For _GA102, pFlcnUcode must be of the BOOT_FROM_HS variant.
 *
 * Note: callers are expected to reset pKernelFlcn before calling this
 * function.

 * @param[in]     pGpu            GPU object pointer
 * @param[in]     pKernelGsp      KernelGsp object pointer
 * @param[in]     pFlcnUcode      Falcon ucode to execute
 * @param[in]     pKernelFlcn     KernelFalcon engine to execute on
 * @param[inout]  pMailbox0       Pointer to value of MAILBOX0 to provide/read (or NULL)
 * @param[inout]  pMailbox0       Pointer to value of MAILBOX1 to provide/read (or NULL)
 */
NV_STATUS
kgspExecuteHsFalcon_GA102
(
    OBJGPU *pGpu,
    KernelGsp *pKernelGsp,
    KernelGspFlcnUcode *pFlcnUcode,
    KernelFalcon *pKernelFlcn,
    NvU32 *pMailbox0,
    NvU32 *pMailbox1
)
{
    NV_STATUS status;
    KernelGspFlcnUcodeBootFromHs *pUcode;

    NvU32 data = 0;
    NvU32 dmaCmd;

    NV_ASSERT_OR_RETURN(pFlcnUcode != NULL, NV_ERR_INVALID_ARGUMENT);
    NV_ASSERT_OR_RETURN(pKernelFlcn != NULL, NV_ERR_INVALID_STATE);

    NV_ASSERT_OR_RETURN(pKernelFlcn->bBootFromHs, NV_ERR_NOT_SUPPORTED);
    NV_ASSERT_OR_RETURN(pFlcnUcode->bootType == KGSP_FLCN_UCODE_BOOT_FROM_HS, NV_ERR_NOT_SUPPORTED);

    pUcode = &pFlcnUcode->ucodeBootFromHs;

    NV_ASSERT_OR_RETURN(pUcode->pUcodeMemDesc != NULL, NV_ERR_INVALID_ARGUMENT);

    NV_ASSERT_OR_RETURN(memdescGetAddressSpace(pUcode->pUcodeMemDesc) == ADDR_SYSMEM,
                        NV_ERR_INVALID_ARGUMENT);

    kflcnDisableCtxReq_HAL(pGpu, pKernelFlcn);

    // Program TRANSCFG to fetch the DMA data
    data = GPU_REG_RD32(pGpu, pKernelFlcn->fbifBase + NV_PFALCON_FBIF_TRANSCFG(0 /* ctxDma */));
    data = FLD_SET_DRF(_PFALCON, _FBIF_TRANSCFG, _TARGET, _COHERENT_SYSMEM, data);
    data = FLD_SET_DRF(_PFALCON, _FBIF_TRANSCFG, _MEM_TYPE, _PHYSICAL, data);
    GPU_REG_WR32(pGpu, pKernelFlcn->fbifBase + NV_PFALCON_FBIF_TRANSCFG(0 /* ctxDma */), data);

    // Prepare DMA command
    dmaCmd = 0;
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _WRITE, _FALSE, dmaCmd);
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _SIZE, _256B, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _CTXDMA, 0, dmaCmd);

    // Prepare DMA command for IMEM
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _IMEM, _TRUE, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _SEC, 0x1, dmaCmd);

    // Perform DMA for IMEM
    {
        RmPhysAddr srcPhysAddr = memdescGetPhysAddr(pUcode->pUcodeMemDesc, AT_GPU, 0);
        srcPhysAddr = srcPhysAddr + pUcode->codeOffset - pUcode->imemVa;

        status = s_dmaTransfer_GA102(pGpu, pKernelFlcn,
                                     pUcode->imemPa,    // dest
                                     pUcode->imemVa,    // memOff
                                     srcPhysAddr,       // srcPhysAddr
                                     pUcode->imemSize,  // sizeInBytes
                                     dmaCmd);
        if (status != NV_OK)
        {
            LogStr("NVX [OPENRM-HSFLCN]: IMEM dma failed status=");
            LogHex(status);
            LogStr(" basePA=");
            LogHex(memdescGetPhysAddr(pUcode->pUcodeMemDesc, AT_GPU, 0));
            LogStr(" codeOff=");
            LogHex(pUcode->codeOffset);
            LogStr(" imemVa=");
            LogHex(pUcode->imemVa);
            LogStr(" imemSize=");
            LogHex(pUcode->imemSize);
            LogStr("\n");
            return status;
        }
    }

    // Prepare DMA command for DMEM
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _IMEM, _FALSE, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _SEC, 0x0, dmaCmd);
    if (pUcode->dmemVa != FLCN_DMEM_VA_INVALID)
    {
        dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _SET_DMTAG, _TRUE, dmaCmd);
    }

    // Perform DMA for DMEM
    {
        NvU32 memOff = 0;

        RmPhysAddr srcPhysAddr = memdescGetPhysAddr(pUcode->pUcodeMemDesc, AT_GPU, 0);
        srcPhysAddr += pUcode->dataOffset;
        if (pUcode->dmemVa != FLCN_DMEM_VA_INVALID)
        {
            srcPhysAddr -= pUcode->dmemVa;
            memOff = pUcode->dmemVa;
        }

        status = s_dmaTransfer_GA102(pGpu, pKernelFlcn,
                                     pUcode->dmemPa,    // dest
                                     memOff,            // memOff
                                     srcPhysAddr,       // srcPhysAddr
                                     pUcode->dmemSize,  // sizeInBytes
                                     dmaCmd);
        if (status != NV_OK)
        {
            LogStr("NVX [OPENRM-HSFLCN]: DMEM dma failed status=");
            LogHex(status);
            LogStr(" srcPA=");
            LogHex(srcPhysAddr);
            LogStr(" dataOff=");
            LogHex(pUcode->dataOffset);
            LogStr(" dmemVa=");
            LogHex(pUcode->dmemVa);
            LogStr(" dmemSize=");
            LogHex(pUcode->dmemSize);
            LogStr("\n");
            return status;
        }
    }

    // Program BROM registers for PKC signature validation.
    {
        kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_BROM_PARAADDR(0), pUcode->hsSigDmemAddr);

        kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_BROM_ENGIDMASK, pUcode->engineIdMask);

        kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_BROM_CURR_UCODE_ID,
                               DRF_NUM(_PFALCON2_FALCON, _BROM_CURR_UCODE_ID, _VAL, pUcode->ucodeId));

        kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_MOD_SEL,
                               DRF_NUM(_PFALCON2_FALCON, _MOD_SEL, _ALGO, NV_PFALCON2_FALCON_MOD_SEL_ALGO_RSA3K));
    }

    // Set BOOTVEC to start of secure code.
    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_BOOTVEC, pUcode->imemVa);

    // Write mailboxes if requested.
    if (pMailbox0 != NULL)
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0, *pMailbox0);
    if (pMailbox1 != NULL)
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX1, *pMailbox1);

    // Start CPU now.
    kflcnStartCpu_HAL(pGpu, pKernelFlcn);

    // Wait for completion.
    {
        NvU64 nvxWaitStartNs = 0, nvxWaitEndNs = 0, nvxFreq = 0;
        NvU32 nvxFallback = 0;
        (void)osGetCurrentTick(&nvxWaitStartNs);
        status = kflcnWaitForHalt_HAL(pGpu, pKernelFlcn, GPU_TIMEOUT_DEFAULT, 0);
        if (status != NV_OK)
        {
            (void)osGetCurrentTick(&nvxWaitEndNs);
            nvx_openrm_get_time_diag(&nvxFreq, &nvxFallback);
            LogStr("NVX [OPENRM-HSFLCN]: WaitForHalt status=");
            LogHex(status);
            LogStr(" elapsedNs=");
            LogHex(nvxWaitEndNs >= nvxWaitStartNs ? nvxWaitEndNs - nvxWaitStartNs : 0);
            LogStr(" qpcFreq=");
            LogHex(nvxFreq);
            LogStr(" qpcFb=");
            LogHex(nvxFallback);
            LogStr(" cpuctl=");
            LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_CPUCTL));
            LogStr(" mb0=");
            LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0));
            LogStr(" mb1=");
            LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX1));
            LogStr("\n");
        }
    }

    // Read mailboxes if requested.
    if (pMailbox0 != NULL)
        *pMailbox0 = kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0);
    if (pMailbox1 != NULL)
        *pMailbox1 = kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX1);

    return status;
}
