import {expect, test} from '@playwright/test';

test('ajuste CPU, inspección de la red, comparación y recarga', async ({page,request})=>{
  test.setTimeout(180000);
  const loaded=(await (await request.get('/api/status')).json()).model;
  if(!loaded)test.info().annotations.push({type:'setup',description:'Carga Qwen local temporalmente'});
  const failures:string[]=[];
  page.on('pageerror', e=>failures.push(e.message));
  const button=(name:string)=>page.getByRole('button',{name,exact:true});
  await page.goto('/');
  if(!loaded)await button('Cargar Qwen local').click();
  await expect(page.locator('.model-tree')).toBeVisible({timeout:45000});
  await button('Entrenar').click();
  await page.getByRole('spinbutton',{name:'Pasos',exact:true}).fill('3');
  await button('Entrenar adaptador').click();
  await expect(page.getByText('Completado',{exact:true})).toBeVisible({timeout:90000});
  await expect(page.getByRole('img',{name:'Pérdida por paso'})).toBeVisible();
  for(const name of ['Órbita','Historial','Circuito']){
    await button(name).click();
    await expect(page.getByRole('group',{name:name+' por bloque'})).toBeVisible();
  }
  await page.getByText('Peso individual (base + ΔW)').click();
  await expect(page.getByTestId('effective')).toBeVisible();
  const last=await page.getByTestId('effective').innerText();
  await page.getByRole('slider',{name:'Paso de entrenamiento'}).press('Home');
  await expect(page.getByTestId('effective')).not.toHaveText(last);
  await button('Gradiente').click();
  await page.locator('.network').getByRole('button',{name:/Bloque 0 ·/}).press('Enter');
  await expect(page.getByText(/Bloque congelado/)).toBeVisible();
  await button('Comparar con la base').click();
  await expect(page.locator('.answer-pair p')).toHaveCount(2,{timeout:60000});
  await page.reload();
  await button('Entrenar').click();
  await expect(page.getByText('Completado',{exact:true})).toBeVisible();
  await button('Mapas').click();
  await button('Órbita').click();
  await expect(page.getByRole('group',{name:'Órbita por bloque'})).toBeVisible();
  expect(failures).toEqual([]);
});
